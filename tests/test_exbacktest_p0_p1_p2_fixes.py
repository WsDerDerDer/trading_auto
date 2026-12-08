# -*- coding: utf-8 -*-
"""exbacktest P0-13 / P1-08 / P2-08 全量改造回归测试。"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import List

import pytest

from exbacktest import (
    AccountBacktestSpec,
    BacktestConfig,
    BacktestContext,
    BacktestEngine,
    BacktestExchangeAdapter,
    BacktestStrategy,
    Bar,
    FeeSchedule,
    FillConfig,
    FundingEvent,
    InstrumentConfig,
    IntraBarPath,
    MarketFillTiming,
    MultiAccountBacktestEngine,
    SimulatedBroker,
    align_bars_by_ts,
    align_bars_cross_exchange,
    bars_from_exdata,
    instrument_from_exdata,
)
from exexec.exchanges.base import GridExchangeError, GridOrderRejected
from exexec.models import Fill, MarginMode, MarketPrecision, OrderRequest, OrderStatus, Side

H_MS = 3600 * 1000
D_MS = 24 * H_MS


def _bar(
    idx: int,
    o: str,
    h: str,
    l: str,
    c: str,
    v: str = "1000",
    *,
    symbol: str = "BTC/USDT:USDT",
    tf: str = "1h",
    step_ms: int = H_MS,
    base_ts: int = 1_700_000_000_000,
) -> Bar:
    return Bar(
        ts=base_ts + idx * step_ms,
        open=Decimal(o),
        high=Decimal(h),
        low=Decimal(l),
        close=Decimal(c),
        volume=Decimal(v),
        closed=True,
        symbol=symbol,
        timeframe=tf,
    )


def _fut_inst(
    symbol: str = "BTC/USDT:USDT",
    *,
    leverage: str = "10",
    max_leverage: str | None = None,
    margin_mode: MarginMode = MarginMode.ISOLATED,
    is_inverse: bool | None = False,
    ct_val: str = "1",
    mmr: str = "0.05",
    min_notional: str = "5",
    tiers=None,
) -> InstrumentConfig:
    return InstrumentConfig(
        symbol=symbol,
        exchange="okx",
        market_type="futures",
        precision=MarketPrecision(
            amount_step=Decimal("1" if is_inverse else "0.01"),
            price_tick=Decimal("0.1"),
            min_notional=Decimal(min_notional),
            contract_size=Decimal(ct_val),
            min_amount=Decimal("1" if is_inverse else "0.01"),
        ),
        is_inverse=is_inverse,
        leverage=Decimal(leverage),
        max_leverage=Decimal(max_leverage) if max_leverage is not None else None,
        margin_mode=margin_mode,
        maintenance_margin_rate=Decimal(mmr),
        tiers=tiers,
    )


def _spot_inst(symbol: str = "BTC/USDT", *, min_notional: str = "5") -> InstrumentConfig:
    return InstrumentConfig(
        symbol=symbol,
        exchange="okx",
        market_type="spot",
        precision=MarketPrecision(
            amount_step=Decimal("0.001"),
            price_tick=Decimal("0.1"),
            min_notional=Decimal(min_notional),
            contract_size=Decimal("1"),
            min_amount=Decimal("0.001"),
        ),
    )


# =========================================================================== #
# P0-13 回归测试
# =========================================================================== #


def test_p0_13_bars_from_exdata_volume_fallback_to_base_volume() -> None:
    """bars_from_exdata 优先读 volume，缺失时回退 base_volume（非 0）。"""
    rows = [
        {"ts": 1000, "open": "10", "high": "12", "low": "9", "close": "11", "base_volume": "42.5", "closed": True},
        {"ts": 2000, "open": "11", "high": "13", "low": "10", "close": "12", "volume": "15", "base_volume": "99", "closed": True},
    ]
    bars = bars_from_exdata(rows, symbol="BTC/USDT")
    assert len(bars) == 2
    assert bars[0].volume == Decimal("42.5")
    assert bars[1].volume == Decimal("15")


def test_p0_13_instrument_from_exdata_is_inverse_and_inferred() -> None:
    """is_inverse 优先读 spec['is_inverse']，缺失时传 None 由 InstrumentConfig 推断。"""
    # 1. 显式 is_inverse=True
    inst_explicit = instrument_from_exdata(
        {
            "exchange": "okx",
            "market_type": "futures",
            "base": "BTC",
            "quote": "USD",
            "settle": "BTC",
            "is_inverse": True,
            "contract_value": 100,
        }
    )
    assert inst_explicit.is_inverse is True

    # 2. 缺失 is_inverse 与 contract_type 时，由 BTC/USD:BTC 符号自动推断为 True
    inst_inferred = instrument_from_exdata(
        {
            "exchange": "okx",
            "market_type": "futures",
            "base": "BTC",
            "quote": "USD",
            "settle": "BTC",
            "contract_value": 100,
        }
    )
    assert inst_inferred.symbol == "BTC/USD:BTC"
    assert inst_inferred.is_inverse is True


def test_p0_13_stop_limit_monotonic_crash_immediate_taker_fill() -> None:
    """单边暴跌 K 线（无反弹段）SELL Stop-Limit 触发后立即按 Taker 费率 + 滑点成交。"""
    sym = "BTC/USDT:USDT"
    broker = SimulatedBroker(
        {sym: _fut_inst(sym, leverage="2")},
        BacktestConfig(
            initial_cash=Decimal("10000"),
            fee_schedule=FeeSchedule(maker_rate=Decimal("0.0002"), taker_rate=Decimal("0.001")),
            fill_config=FillConfig(taker_slippage_bp=Decimal("10")),  # 0.1%
        ),
    )
    broker.step_bar(_bar(0, "100", "101", "99", "100", symbol=sym))
    broker.submit_market_order(sym, Side.BUY, Decimal("1"))
    broker.submit_stop_limit_order(sym, Side.SELL, Decimal("1"), Decimal("89"), Decimal("90"), reduce_only=True)

    # 单边暴跌：open=95, high=95, low=80, close=80，全程无上行段
    fills = broker.step_bar(_bar(1, "95", "95", "80", "80", symbol=sym))
    assert len(fills) == 1
    f = fills[0]
    # trig_px = 90，taker 滑点 10bp -> 90 * (1 - 0.001) = 89.91 >= limit(89)
    assert f.price == Decimal("89.91")
    # 必须按 taker_rate=0.001 计费（而非 maker_rate=0.0002）
    assert f.fee_cost == Decimal("89.91") * Decimal("0.001")
    assert broker.positions[sym].signed_contracts == Decimal("0")


def test_p0_13_intraday_liquidation_before_take_profit_and_on_fill_metrics() -> None:
    """先暴跌穿爆仓价后反弹触止盈的 K 线必须先强平、撤止盈、生成 Fill/RoundTrip 并触发 on_fill。"""
    sym = "BTC/USDT:USDT"
    inst = _fut_inst(sym, leverage="10", mmr="0.05", margin_mode=MarginMode.ISOLATED)
    bars = [
        _bar(0, "100", "101", "99", "100", symbol=sym),
        # 阳线 HEURISTIC 路径 O->L->H->C: 100 -> 85（穿爆仓价）-> 115（原止盈价 110）-> 112
        _bar(1, "100", "115", "85", "112", symbol=sym),
    ]
    on_fill_events: List[Fill] = []

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
            if bar.ts == bars[0].ts:
                ctx.buy_market(sym, Decimal("10"))  # IM = 100
                ctx.sell_limit(sym, Decimal("10"), Decimal("110"), post_only=True, reduce_only=True)

        def on_fill(self, ctx: BacktestContext, fill: Fill) -> None:
            on_fill_events.append(fill)

    cfg = BacktestConfig(
        initial_cash=Decimal("105"),
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0.001")),
        fill_config=FillConfig(intra_bar_path=IntraBarPath.OLHC),
    )
    res = BacktestEngine({sym: inst}, cfg).run(S(), {sym: bars})
    assert res.metrics.liquidation_count == 1
    assert res.liquidations[0].liquidation_price == Decimal("85")
    # 强平必须产生正式 Fill、触发 on_fill 并计入 RoundTrip/胜率统计
    assert len(on_fill_events) == 1
    assert on_fill_events[0].side is Side.SELL
    assert on_fill_events[0].price == Decimal("85")
    assert res.metrics.total_round_trips == 1
    assert res.metrics.win_rate == Decimal("0")
    assert res.round_trips[0].net_pnl < Decimal("0")


def test_p0_13_cross_margin_bankruptcy_deficit_and_non_negative_balance() -> None:
    """全仓暴跌穿仓时记录 bankruptcy_deficit 且余额截断为 0 不出现异常负值。"""
    sym = "BTC/USDT:USDT"
    inst = _fut_inst(sym, leverage="10", mmr="0.05", margin_mode=MarginMode.CROSS)
    broker = SimulatedBroker(
        {sym: inst},
        BacktestConfig(
            initial_cash=Decimal("105"),
            fee_schedule=FeeSchedule(Decimal("0"), Decimal("0.001")),
        ),
    )
    broker.step_bar(_bar(0, "100", "101", "99", "100", symbol=sym))
    broker.submit_market_order(sym, Side.BUY, Decimal("10"))  # 开仓费 1, 余额 104
    # 暴跌到 50：亏损 500 + 强平费 0.5 = 500.5，穿仓负债 = 500.5 - 104 = 396.5
    fills = broker.step_bar(_bar(1, "100", "100", "50", "50", symbol=sym))
    assert len(fills) == 1
    assert len(broker.liquidations) == 1
    assert broker.bankruptcy_deficit == Decimal("396.5")
    assert broker.liquidations[0].bankruptcy_deficit == Decimal("396.5")
    bal = broker._balance("USDT")
    assert bal.total == Decimal("0")
    assert bal.free == Decimal("0")


def test_p0_13_funding_uses_bar_open_no_lookahead() -> None:
    """资金费率 evt.ts == bar.ts 必须使用 bar.open 结算，消除 1 根 K 线前视偏差。"""
    sym = "BTC/USDT:USDT"
    bars = [
        _bar(0, "100", "101", "99", "100", symbol=sym),
        _bar(1, "100", "150", "99", "140", symbol=sym),  # open=100, close=140
    ]
    funding = [FundingEvent(ts=bars[1].ts, symbol=sym, rate=Decimal("0.01"))]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
            if bar.ts == bars[0].ts:
                ctx.buy_market(sym, Decimal("1"))

    res = BacktestEngine(
        {sym: _fut_inst(sym)},
        BacktestConfig(initial_cash=Decimal("1000"), fee_schedule=FeeSchedule(Decimal("0"), Decimal("0"))),
        funding_events={sym: funding},
    ).run(S(), {sym: bars})
    # 按 bar.open=100 结算：1 * 100 * 0.01 = 1.00（而非 bar.close=140 的 1.40）
    assert res.metrics.total_funding_quote == Decimal("1.00")


def test_p0_13_tif_ioc_fok_and_post_only_fallback() -> None:
    """完整验证 IOC 立即撤单、FOK 不可全成拒单、post-only fallback 降级普通限价。"""
    sym = "BTC/USDT"
    broker = SimulatedBroker(
        {sym: _spot_inst(sym)},
        BacktestConfig(
            initial_cash=Decimal("10000"),
            fee_schedule=FeeSchedule(Decimal("0.0002"), Decimal("0.001")),
            fill_config=FillConfig(volume_participation_cap=Decimal("0.1")),  # 上限 100 * 0.1 = 10
        ),
    )
    broker.step_bar(_bar(0, "100", "101", "99", "100", v="100", symbol=sym))

    # 1. IOC 未吃单 -> 立即撤单，不得留作 OPEN 挂单
    res_ioc = broker.submit_order(
        OrderRequest(symbol=sym, side=Side.BUY, qty=Decimal("1"), price=Decimal("95"), post_only=False, time_in_force="IOC")
    )
    assert res_ioc.status is OrderStatus.CANCELED
    assert res_ioc.filled == Decimal("0")
    assert broker.get_open_orders(sym) == []

    # 2. FOK 不可全成（价格不吃单 or 超过成交量上限 10）-> 直接拒单
    with pytest.raises(GridOrderRejected) as exc_fok1:
        broker.submit_order(
            OrderRequest(symbol=sym, side=Side.BUY, qty=Decimal("1"), price=Decimal("95"), post_only=False, time_in_force="FOK")
        )
    assert exc_fok1.value.payload.get("reason") == "fok_unfillable"

    with pytest.raises(GridOrderRejected) as exc_fok2:
        broker.submit_order(
            OrderRequest(symbol=sym, side=Side.BUY, qty=Decimal("15"), price=Decimal("100"), post_only=False, time_in_force="FOK")
        )
    assert exc_fok2.value.payload.get("reason") == "fok_unfillable"

    # 3. FOK 可全成 -> 立即全成
    res_fok_ok = broker.submit_order(
        OrderRequest(symbol=sym, side=Side.BUY, qty=Decimal("5"), price=Decimal("100"), post_only=False, time_in_force="FOK")
    )
    assert res_fok_ok.status is OrderStatus.CLOSED
    assert res_fok_ok.filled == Decimal("5")

    # 4. post_only=True + fallback="limit" 穿盘 -> 降级为普通限价单立即吃单
    res_fb = broker.submit_order(
        OrderRequest(symbol=sym, side=Side.BUY, qty=Decimal("2"), price=Decimal("100"), post_only=True, fallback="limit")
    )
    assert res_fb.status is OrderStatus.CLOSED
    assert res_fb.filled == Decimal("2")


# =========================================================================== #
# P1-08 回归测试
# =========================================================================== #


def test_p1_08_adapter_fetch_ohlcv_no_lookahead() -> None:
    """BacktestExchangeAdapter.fetch_ohlcv 严格无前视，支持 since 与 limit。"""
    sym = "BTC/USDT"
    bars = [
        _bar(0, "100", "101", "99", "100", symbol=sym),
        _bar(1, "100", "105", "99", "104", symbol=sym),
        _bar(2, "104", "108", "103", "107", symbol=sym),
    ]
    seen_counts: List[int] = []

    class S(BacktestStrategy):
        async def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
            rows = await ctx.adapter.fetch_ohlcv(sym, timeframe="1h")
            seen_counts.append(len(rows))
            assert rows[-1][0] == bar.ts
            if len(rows) == 3:
                limited = await ctx.adapter.fetch_ohlcv(sym, timeframe="1h", limit=2)
                assert [r[0] for r in limited] == [bars[1].ts, bars[2].ts]
                since_rows = await ctx.adapter.fetch_ohlcv(sym, timeframe="1h", since=bars[1].ts, limit=1)
                assert [r[0] for r in since_rows] == [bars[1].ts]

    BacktestEngine({sym: _spot_inst(sym)}).run(S(), {sym: bars})
    assert seen_counts == [1, 2, 3]


def test_p1_08_adapter_prepare_margin_balance_positions_and_indexed_trades() -> None:
    """验证 prepare_margin 归一化与杠杆校验、合约余额冻结、fetch_positions include_zero、fetch_my_trades 索引。"""
    sym = "BTC/USDT:USDT"
    inst = _fut_inst(sym, leverage="5", max_leverage="20", margin_mode=MarginMode.ISOLATED)
    broker = SimulatedBroker(
        {sym: inst},
        BacktestConfig(initial_cash=Decimal("1000"), fee_schedule=FeeSchedule(Decimal("0"), Decimal("0"))),
    )
    adapter = BacktestExchangeAdapter(broker)

    async def _run() -> None:
        await adapter.load_markets()
        # prepare_margin 接受字符串并归一化
        await adapter.prepare_margin(sym, "cross", 10)  # type: ignore[arg-type]
        assert inst.margin_mode is MarginMode.CROSS
        assert inst.leverage == Decimal("10")

        # 超过 max_leverage 报错
        with pytest.raises(GridExchangeError):
            await adapter.prepare_margin(sym, MarginMode.CROSS, 50)

        # 空仓时 fetch_positions 默认过滤零持仓，include_zero=True 返回零持仓
        assert await adapter.fetch_positions(sym) == []
        zero_pos = await adapter.fetch_positions(sym, include_zero=True)
        assert len(zero_pos) == 1
        assert zero_pos[0].contracts == Decimal("0")

        # 推进行情并开仓 10 张 @ 100（名义 1000，10x -> IM = 100）
        broker.step_bar(_bar(0, "100", "101", "99", "100", symbol=sym))
        ord1 = await adapter.create_market_order(sym, Side.BUY, Decimal("10"), reduce_only=False)

        # fetch_balance 正确反映冻结保证金 used=100, free=900
        bals = await adapter.fetch_balance("USDT")
        assert bals["USDT"].used == Decimal("100")
        assert bals["USDT"].free == Decimal("900")
        assert bals["USDT"].total == Decimal("1000")

        # 有仓位时 fetch_positions 默认返回
        pos_list = await adapter.fetch_positions(sym)
        assert len(pos_list) == 1
        assert pos_list[0].contracts == Decimal("10")

        # fetch_my_trades 支持按 order_id 精准索引
        trades = await adapter.fetch_my_trades(sym, order_id=ord1.id)
        assert len(trades) == 1
        assert trades[0].order_id == ord1.id
        assert await adapter.fetch_my_trades(sym, order_id="nonexistent") == []

    asyncio.run(_run())


def test_p1_08_broker_prechecks_reduce_only_cancel_and_unit_separation() -> None:
    """验证非 reduce_only 条件单预检、市价单 min_notional、reduce_only 截断撤单、正反向费用拆分。"""
    lin_sym = "BTC/USDT:USDT"
    inv_sym = "BTC/USD:BTC"
    lin_inst = _fut_inst(lin_sym, leverage="5", is_inverse=False, min_notional="10")
    inv_inst = _fut_inst(inv_sym, leverage="5", is_inverse=True, ct_val="100", min_notional="10")
    broker = SimulatedBroker(
        {lin_sym: lin_inst, inv_sym: inv_inst},
        BacktestConfig(
            initial_balances={"USDT": Decimal("100"), "BTC": Decimal("1")},
            quote_currency="USDT",
            fee_schedule=FeeSchedule(Decimal("0.001"), Decimal("0.001")),
        ),
    )
    broker.step_bars([
        _bar(0, "100", "101", "99", "100", symbol=lin_sym),
        _bar(0, "50000", "50500", "49500", "50000", symbol=inv_sym),
    ])

    # 1. 市价单 min_notional 校验（0.05 * 100 = 5 < 10 -> 拒单）
    with pytest.raises(GridOrderRejected) as exc_mn:
        broker.submit_market_order(lin_sym, Side.BUY, Decimal("0.05"))
    assert exc_mn.value.payload.get("reason") == "min_notional"

    # 2. 非 reduce_only 条件单保证金预检（需要 1000/5=200 > 100 -> 拒单）
    with pytest.raises(GridOrderRejected) as exc_sm:
        broker.submit_stop_market_order(lin_sym, Side.BUY, Decimal("10"), Decimal("100"), reduce_only=False)
    assert exc_sm.value.payload.get("reason") == "insufficient_funds"

    with pytest.raises(GridOrderRejected) as exc_sl:
        broker.submit_stop_limit_order(lin_sym, Side.BUY, Decimal("10"), Decimal("100"), Decimal("100"), reduce_only=False)
    assert exc_sl.value.payload.get("reason") == "insufficient_funds"

    # 3. reduce_only 被持仓截断成交后立即撤销剩余挂单
    broker.submit_market_order(lin_sym, Side.BUY, Decimal("1"))  # 开仓 1
    ro_res = broker.submit_order(
        OrderRequest(symbol=lin_sym, side=Side.SELL, qty=Decimal("2"), price=Decimal("100"), post_only=False, reduce_only=True)
    )
    assert ro_res.filled == Decimal("1")
    assert ro_res.remaining == Decimal("1")
    assert ro_res.status is OrderStatus.CANCELED
    assert broker.get_open_orders(lin_sym) == []

    # 4. 正向（USDT）与反向（BTC）合约费用单位分离
    broker.submit_market_order(inv_sym, Side.BUY, Decimal("1"))  # 1 张 = 100 USD @ 50000 = 0.002 BTC, fee = 0.000002 BTC
    assert broker.total_fees_by_currency["USDT"] == Decimal("0.2")
    assert broker.total_fees_by_currency["BTC"] == Decimal("0.000002")
    assert broker.total_fees_quote == Decimal("0.2")
    assert broker.total_fees_base == Decimal("0.000002")


def test_p1_08_same_ts_batch_order_independent_liquidation() -> None:
    """同 ts 批次先统一更新所有标的 last_prices 再强平，消除字典序依赖。"""
    def _run_pair(sym_a: str, sym_b: str) -> int:
        inst_a = _fut_inst(sym_a, leverage="10", mmr="0.05", margin_mode=MarginMode.CROSS)
        inst_b = _fut_inst(sym_b, leverage="10", mmr="0.05", margin_mode=MarginMode.CROSS)
        bars_a = [
            _bar(0, "100", "100", "100", "100", symbol=sym_a),
            # sym_a 暴跌到 85（浮亏 -150）
            _bar(1, "100", "100", "85", "85", symbol=sym_a),
        ]
        bars_b = [
            _bar(0, "100", "100", "100", "100", symbol=sym_b),
            # sym_b 同步暴涨到 130（浮盈 +300，全仓下足以拯救 sym_a 不被强平）
            _bar(1, "100", "130", "100", "130", symbol=sym_b),
        ]

        class S(BacktestStrategy):
            def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
                if bar.ts == bars_a[0].ts:
                    if bar.symbol == sym_a:
                        ctx.buy_market(sym_a, Decimal("10"))
                    elif bar.symbol == sym_b:
                        ctx.buy_market(sym_b, Decimal("10"))

        res = BacktestEngine(
            {sym_a: inst_a, sym_b: inst_b},
            BacktestConfig(initial_cash=Decimal("250"), fee_schedule=FeeSchedule(Decimal("0"), Decimal("0"))),
        ).run(S(), {sym_a: bars_a, sym_b: bars_b})
        return res.metrics.liquidation_count

    # 无论下跌标的字典序靠前（AAA）还是靠后（ZZZ），结果必须完全一致（0 强平）
    assert _run_pair("AAA/USDT:USDT", "ZZZ/USDT:USDT") == 0
    assert _run_pair("ZZZ/USDT:USDT", "AAA/USDT:USDT") == 0


def test_p1_08_metrics_periods_per_year_and_no_equity_curve_drawdown() -> None:
    """可配置 periods_per_year（252 美股 vs 365 加密），且 record_equity_curve=False 仍维护回撤与 bar 数。"""
    sym = "SPY/USDT"
    bars = [
        _bar(0, "100", "100", "100", "100", symbol=sym, tf="1d", step_ms=D_MS),
        _bar(1, "100", "120", "100", "120", symbol=sym, tf="1d", step_ms=D_MS),
        _bar(2, "120", "120", "90", "90", symbol=sym, tf="1d", step_ms=D_MS),
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
            if bar.ts == bars[0].ts:
                ctx.buy_market(sym, Decimal("5"))

    cfg = BacktestConfig(
        initial_cash=Decimal("1000"),
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0")),
        record_equity_curve=False,
        trading_days_per_year=252,
    )
    res = BacktestEngine({sym: _spot_inst(sym)}, cfg).run(S(), {sym: bars})
    assert res.equity_curve == []
    assert res.metrics.periods_per_year == 252
    assert res.metrics.bars_processed == 3
    # bar 1 净值 = 500 + 5*120 = 1100，bar 2 净值 = 500 + 5*90 = 950 -> 回撤 150
    assert res.metrics.max_drawdown == Decimal("150")
    assert res.metrics.max_drawdown_pct > Decimal("13")


# =========================================================================== #
# P2-08 回归测试
# =========================================================================== #


def test_p2_08_hedge_mode_independent_long_and_short_positions() -> None:
    """Hedge Mode 下多空持仓独立开平，不互相净额相消。"""
    sym = "BTC/USDT:USDT"
    broker = SimulatedBroker(
        {sym: _fut_inst(sym, leverage="5", margin_mode=MarginMode.CROSS)},
        BacktestConfig(
            initial_cash=Decimal("10000"),
            fee_schedule=FeeSchedule(Decimal("0"), Decimal("0")),
            hedge_mode=True,
        ),
    )
    broker.step_bar(_bar(0, "100", "101", "99", "100", symbol=sym))

    # 独立开多 2 与开空 1
    broker.submit_market_order(sym, Side.BUY, Decimal("2"), position_side="long")
    broker.submit_market_order(sym, Side.SELL, Decimal("1"), position_side="short")

    pos_long = broker.get_position(sym, position_side="long")
    pos_short = broker.get_position(sym, position_side="short")
    assert pos_long is not None and pos_long.contracts == Decimal("2") and pos_long.side == "long"
    assert pos_short is not None and pos_short.contracts == Decimal("1") and pos_short.side == "short"

    all_pos = broker.get_positions(sym)
    assert len(all_pos) == 2

    # 价格涨到 110：平掉多头 2 赚 +20，空头 1 保持不动（浮亏 -10）
    broker.step_bar(_bar(1, "110", "110", "110", "110", symbol=sym))
    broker.submit_market_order(sym, Side.SELL, Decimal("2"), position_side="long")
    assert broker.get_position(sym, position_side="long").contracts == Decimal("0")  # type: ignore[union-attr]
    assert broker.get_position(sym, position_side="short").contracts == Decimal("1")  # type: ignore[union-attr]
    assert broker.total_equity() == Decimal("10010")


def test_p2_08_multi_strategy_virtual_ledger_attribution() -> None:
    """BacktestEngine.run_multi 支持多策略并发运行与按 strategy_id 虚拟账本归因。"""
    sym = "BTC/USDT:USDT"
    bars = [
        _bar(0, "100", "100", "100", "100", symbol=sym),
        _bar(1, "110", "110", "110", "110", symbol=sym),
    ]
    fills_a: List[Fill] = []
    fills_b: List[Fill] = []

    class StratLong(BacktestStrategy):
        strategy_id = "strat_long"

        def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
            if bar.ts == bars[0].ts:
                ctx.buy_market(sym, Decimal("1"), position_side="long")
            elif bar.ts == bars[1].ts:
                ctx.sell_market(sym, Decimal("1"), position_side="long")

        def on_fill(self, ctx: BacktestContext, fill: Fill) -> None:
            fills_a.append(fill)

    class StratShort(BacktestStrategy):
        strategy_id = "strat_short"

        def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
            if bar.ts == bars[0].ts:
                ctx.sell_market(sym, Decimal("1"), position_side="short")
            elif bar.ts == bars[1].ts:
                ctx.buy_market(sym, Decimal("1"), position_side="short")

        def on_fill(self, ctx: BacktestContext, fill: Fill) -> None:
            fills_b.append(fill)

    cfg = BacktestConfig(
        initial_cash=Decimal("10000"),
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0")),
        hedge_mode=True,
    )
    res = BacktestEngine({sym: _fut_inst(sym, margin_mode=MarginMode.CROSS)}, cfg).run_multi(
        [StratLong(), StratShort()],
        {sym: bars},
    )
    assert "strat_long" in res.strategy_attributions
    assert "strat_short" in res.strategy_attributions
    assert res.strategy_attributions["strat_long"].net_pnl == Decimal("10")
    assert res.strategy_attributions["strat_short"].net_pnl == Decimal("-10")
    assert res.strategy_attributions["strat_long"].win_rate == Decimal("1")
    assert res.strategy_attributions["strat_short"].win_rate == Decimal("0")


def test_p2_08_multi_account_backtest_engine_isolated_margin_pools() -> None:
    """MultiAccountBacktestEngine 隔离多账号保证金池：高杠杆账号爆仓不影响稳健账号。"""
    sym = "BTC/USDT:USDT"
    bars = [
        _bar(0, "100", "101", "99", "100", symbol=sym),
        _bar(1, "100", "100", "85", "92", symbol=sym),
    ]

    class RiskyStrat(BacktestStrategy):
        strategy_id = "risky"

        def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
            if bar.ts == bars[0].ts:
                ctx.buy_market(sym, Decimal("10"))  # 10x 满仓

    class SafeStrat(BacktestStrategy):
        strategy_id = "safe"

        def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
            if bar.ts == bars[0].ts:
                ctx.sell_market(sym, Decimal("1"))  # 低杠杆做空，下跌盈利

    engine = MultiAccountBacktestEngine([
        AccountBacktestSpec(
            account_id="acc_risky",
            instruments={sym: _fut_inst(sym, leverage="10", mmr="0.05", margin_mode=MarginMode.ISOLATED)},
            strategies=[RiskyStrat()],
            config=BacktestConfig(initial_cash=Decimal("105"), fee_schedule=FeeSchedule(Decimal("0"), Decimal("0.001"))),
        ),
        AccountBacktestSpec(
            account_id="acc_safe",
            instruments={sym: _fut_inst(sym, leverage="2", mmr="0.05", margin_mode=MarginMode.ISOLATED)},
            strategies=[SafeStrat()],
            config=BacktestConfig(initial_cash=Decimal("1000"), fee_schedule=FeeSchedule(Decimal("0"), Decimal("0"))),
        ),
    ])
    res = engine.run({sym: bars})

    assert res.account_results["acc_risky"].metrics.liquidation_count == 1
    assert res.account_results["acc_risky"].metrics.final_equity == Decimal("4.00000")
    assert res.account_results["acc_safe"].metrics.liquidation_count == 0
    # 空头 1 @ 100，bar 1 close=92 -> 浮盈 +8
    assert res.account_results["acc_safe"].metrics.final_equity == Decimal("1008")
    assert res.combined_metrics.final_equity == Decimal("1012.00000")


def test_p2_08_align_bars_cross_exchange_asof_and_union() -> None:
    """Binance 00:00 UTC 与 OKX 16:00 UTC 日线交集为空时，asof/union 无前视对齐有效。"""
    # Binance 每日 00:00 UTC
    bn_bars = [
        _bar(0, "100", "105", "98", "102", symbol="BN:BTC", tf="1d", step_ms=D_MS, base_ts=0),
        _bar(1, "102", "108", "101", "106", symbol="BN:BTC", tf="1d", step_ms=D_MS, base_ts=0),
        _bar(2, "106", "110", "104", "109", symbol="BN:BTC", tf="1d", step_ms=D_MS, base_ts=0),
    ]
    # OKX 每日 16:00 UTC（错开 16 小时）
    okx_bars = [
        _bar(0, "101", "104", "99", "103", symbol="OKX:BTC", tf="1d", step_ms=D_MS, base_ts=16 * H_MS),
        _bar(1, "103", "109", "102", "107", symbol="OKX:BTC", tf="1d", step_ms=D_MS, base_ts=16 * H_MS),
        _bar(2, "107", "112", "106", "111", symbol="OKX:BTC", tf="1d", step_ms=D_MS, base_ts=16 * H_MS),
    ]
    # 原交集为空
    inter = align_bars_by_ts({"BN": bn_bars, "OKX": okx_bars})
    assert inter["BN"] == [] and inter["OKX"] == []

    # asof 以 OKX 为基准：所有 3 个 OKX 时间点都能因果匹配到前一根 Binance 日线（lag = 16h <= 24h）
    asof = align_bars_cross_exchange(
        {"BN": bn_bars, "OKX": okx_bars},
        mode="asof",
        reference_symbol="OKX",
        max_lag_ms=24 * H_MS,
    )
    assert len(asof["BN"]) == 3
    assert len(asof["OKX"]) == 3
    assert [b.ts for b in asof["BN"]] == [b.ts for b in asof["OKX"]]
    # 严格无前视：OKX ts=16h 匹配到 BN ts=0h 的 close=102，绝不能看到 BN ts=24h 的 106
    assert asof["BN"][0].close == Decimal("102")
    assert asof["BN"][0].volume == Decimal("0")

    # union 模式覆盖全部 6 个时间点，BN 在 0h 开始有 6 根，OKX 在 16h 开始有 5 根
    union = align_bars_cross_exchange({"BN": bn_bars, "OKX": okx_bars}, mode="union")
    assert len(union["BN"]) == 6
    assert len(union["OKX"]) == 5


# =========================================================================== #
# Review 3 修复回归：R3-MAJOR-2 / R3-MINOR-1 / R3-MINOR-2 / R3-MINOR-3
# =========================================================================== #


def test_r3_major_2_and_minor_3_to_ccxt_symbol_and_inverse_swap() -> None:
    """_to_ccxt_symbol 优先读 ccxt_symbol 否则复用 exdata.symbols.to_ccxt_symbol；识别 INVERSE_SWAP。"""
    from exbacktest.data import _to_ccxt_symbol

    # 1. 优先读取显式 ccxt_symbol
    assert _to_ccxt_symbol({
        "ccxt_symbol": "ETH/USDT:USDT-261225",
        "exchange": "binance",
        "market_type": "futures",
        "base": "ETH",
        "quote": "USDT",
    }) == "ETH/USDT:USDT-261225"

    # 2. 缺失 ccxt_symbol 时复用 exdata.symbols.to_ccxt_symbol：保留交割后缀与反向 settle=base
    assert _to_ccxt_symbol({
        "exchange": "binance",
        "market_type": "futures",
        "base": "BTC",
        "quote": "USDT",
        "native_symbol": "BTCUSDT_261225",
    }) == "BTC/USDT:USDT-261225"

    assert _to_ccxt_symbol({
        "exchange": "binance",
        "market_type": "futures",
        "base": "BTC",
        "quote": "USD",
        "is_inverse": True,
    }) == "BTC/USD:BTC"

    # 3. OKX INVERSE_SWAP（无 is_inverse / settle 字段）正确识别为反向合约
    inst_okx_inv = instrument_from_exdata({
        "exchange": "okx",
        "market_type": "futures",
        "base": "BTC",
        "quote": "USD",
        "contract_type": "INVERSE_SWAP",
        "contract_value": 100,
    })
    assert inst_okx_inv.symbol == "BTC/USD:BTC"
    assert inst_okx_inv.is_inverse is True

    # 4. contract_type 为未明确区分正反向的 "PERPETUAL" 时传 None 由 InstrumentConfig 推断
    inst_perp_inv = instrument_from_exdata({
        "exchange": "binance",
        "market_type": "futures",
        "base": "BTC",
        "quote": "USD",
        "settle": "BTC",
        "contract_type": "PERPETUAL",
        "contract_value": 100,
    })
    assert inst_perp_inv.symbol == "BTC/USD:BTC"
    assert inst_perp_inv.is_inverse is True

    inst_perp_lin = instrument_from_exdata({
        "exchange": "binance",
        "market_type": "futures",
        "base": "BTC",
        "quote": "USDT",
        "settle": "USDT",
        "contract_type": "PERPETUAL",
        "contract_value": 1,
    })
    assert inst_perp_lin.symbol == "BTC/USDT:USDT"
    assert inst_perp_lin.is_inverse is False


def test_r3_minor_1_fill_config_realistic_and_recommended_presets() -> None:
    """FillConfig() 默认构造保持向后兼容，新增 realistic() 与 recommended() 推荐预设。"""
    default_cfg = FillConfig()
    assert default_cfg.market_fill_timing is MarketFillTiming.CURRENT_CLOSE
    assert default_cfg.spread_bp == Decimal("0")
    assert default_cfg.taker_slippage_bp == Decimal("0")

    real_cfg = FillConfig.realistic()
    assert real_cfg.market_fill_timing is MarketFillTiming.NEXT_OPEN
    assert real_cfg.spread_bp == Decimal("2")
    assert real_cfg.taker_slippage_bp == Decimal("3")

    rec_cfg = FillConfig.recommended()
    assert rec_cfg == real_cfg


def test_r3_minor_2_adapter_fetch_order_by_client_id() -> None:
    """BacktestExchangeAdapter.fetch_order_by_client_id 按 client_id 查找订单，未找到返回 None。"""
    sym = "BTC/USDT:USDT"
    broker = SimulatedBroker(
        {sym: _fut_inst(sym, leverage="5")},
        BacktestConfig(initial_cash=Decimal("10000"), fee_schedule=FeeSchedule(Decimal("0"), Decimal("0"))),
    )
    adapter = BacktestExchangeAdapter(broker)

    async def _run() -> None:
        await adapter.load_markets()
        broker.step_bar(_bar(0, "100", "101", "99", "100", symbol=sym))

        # 1. 挂单（OPEN）按 client_id 可查到
        open_res = await adapter.create_order(
            OrderRequest(
                symbol=sym,
                side=Side.BUY,
                qty=Decimal("1"),
                price=Decimal("90"),
                post_only=True,
                client_id="cid-open-001",
            )
        )
        found_open = await adapter.fetch_order_by_client_id("cid-open-001", sym)
        assert found_open is not None
        assert found_open.id == open_res.id
        assert found_open.client_id == "cid-open-001"
        assert found_open.status is OrderStatus.OPEN

        # 2. 已成交市价单（CLOSED）按 client_id 也可查到
        mkt_res = await adapter.create_market_order(
            sym, Side.BUY, Decimal("2"), reduce_only=False, client_id="cid-mkt-002"
        )
        found_mkt = await adapter.fetch_order_by_client_id("cid-mkt-002", sym)
        assert found_mkt is not None
        assert found_mkt.id == mkt_res.id
        assert found_mkt.status is OrderStatus.CLOSED

        # 3. 不存在的 client_id、空字符串或 symbol 不匹配均返回 None
        assert await adapter.fetch_order_by_client_id("cid-missing", sym) is None
        assert await adapter.fetch_order_by_client_id("", sym) is None
        assert await adapter.fetch_order_by_client_id("cid-open-001", "ETH/USDT:USDT") is None

    asyncio.run(_run())
