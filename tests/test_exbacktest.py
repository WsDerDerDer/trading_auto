# -*- coding: utf-8 -*-
"""exbacktest 严谨性与准确性回归测试。"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import List

import pytest

from exbacktest import (
    BacktestConfig,
    BacktestContext,
    BacktestEngine,
    BacktestStrategy,
    Bar,
    FeeSchedule,
    FillConfig,
    FundingEvent,
    InstrumentConfig,
    IntraBarPath,
    LimitFillMode,
    MarketFillTiming,
    align_bars_by_ts,
    bars_from_exdata,
    bars_from_json,
    bars_to_json,
    instrument_from_exdata,
)
from exexec.exchanges.base import GridNotSupported, GridOrderRejected
from exexec.models import MarginMode, MarketPrecision, OrderRequest, OrderStatus, Side

H_MS = 3600 * 1000


def _bar(
    idx: int,
    o: str,
    h: str,
    l: str,
    c: str,
    v: str = "100",
    *,
    symbol: str = "BTC/USDT",
    tf: str = "1h",
    closed: bool = True,
) -> Bar:
    return Bar(
        ts=1_700_000_000_000 + idx * H_MS,
        open=Decimal(o),
        high=Decimal(h),
        low=Decimal(l),
        close=Decimal(c),
        volume=Decimal(v),
        closed=closed,
        symbol=symbol,
        timeframe=tf,
    )


def _spot_inst(symbol: str = "BTC/USDT") -> InstrumentConfig:
    return InstrumentConfig(
        symbol=symbol,
        exchange="okx",
        market_type="spot",
        precision=MarketPrecision(
            amount_step=Decimal("0.001"),
            price_tick=Decimal("0.1"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
            min_amount=Decimal("0.001"),
        ),
    )


def _fut_inst(
    symbol: str = "BTC/USDT:USDT",
    *,
    leverage: str = "10",
    is_inverse: bool = False,
    ct_val: str = "1",
    mmr: str = "0.005",
    tiers=None,
) -> InstrumentConfig:
    return InstrumentConfig(
        symbol=symbol,
        exchange="okx",
        market_type="futures",
        precision=MarketPrecision(
            amount_step=Decimal("1" if is_inverse else "0.01"),
            price_tick=Decimal("0.1"),
            min_notional=Decimal("5"),
            contract_size=Decimal(ct_val),
            min_amount=Decimal("1" if is_inverse else "0.01"),
        ),
        is_inverse=is_inverse,
        leverage=Decimal(leverage),
        margin_mode=MarginMode.ISOLATED,
        maintenance_margin_rate=Decimal(mmr),
        tiers=tiers,
    )


# --------------------------------------------------------------------------- #
# 1. 防前视偏差与数据口径
# --------------------------------------------------------------------------- #

def test_no_lookahead_history_and_resting_order():
    """策略在 bar_t 只能看到 <= t 的 K 线，且 bar_t 挂出的限价单不能在 bar_t 成交。"""
    bars = [
        _bar(0, "100", "105", "90", "100"),
        _bar(1, "100", "102", "94", "96"),
        _bar(2, "96", "101", "95", "100"),
    ]
    seen_lengths: List[int] = []

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            hist = ctx.history(bar.symbol)
            seen_lengths.append(len(hist))
            assert hist[-1].ts == bar.ts
            if len(hist) == 1:
                # bar 0 的 low 是 90，但挂单在 bar 0 收盘后才提交，绝不能在 bar 0 成交
                ctx.buy_limit(bar.symbol, Decimal("1"), Decimal("95"), post_only=True)

    engine = BacktestEngine(
        {"BTC/USDT": _spot_inst()},
        BacktestConfig(initial_cash=Decimal("1000"), fee_schedule=FeeSchedule(Decimal("0"), Decimal("0"))),
    )
    res = engine.run(S(), {"BTC/USDT": bars})
    assert seen_lengths == [1, 2, 3]
    assert len(res.fills) == 1
    # 必须在 bar 1 才成交，成交价 95
    assert res.fills[0].timestamp == bars[1].ts
    assert res.fills[0].price == Decimal("95")


def test_next_open_market_fill_timing():
    """MarketFillTiming.NEXT_OPEN 下，bar_0 提交的市价单在 bar_1 开盘价成交。"""
    bars = [
        _bar(0, "100", "102", "99", "100"),
        _bar(1, "105", "108", "104", "107"),
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == bars[0].ts:
                ctx.buy_market(bar.symbol, Decimal("1"))

    cfg = BacktestConfig(
        initial_cash=Decimal("1000"),
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0.001")),
        fill_config=FillConfig(market_fill_timing=MarketFillTiming.NEXT_OPEN),
    )
    res = BacktestEngine({"BTC/USDT": _spot_inst()}, cfg).run(S(), {"BTC/USDT": bars})
    assert len(res.fills) == 1
    assert res.fills[0].timestamp == bars[1].ts
    assert res.fills[0].price == Decimal("105")


def test_bars_from_exdata_drops_unclosed_and_aligns():
    raw = [
        {"ts": 2000, "open": 10, "high": 12, "low": 9, "close": 11, "volume": 5, "closed": False},
        {"ts": 1000, "open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 3, "closed": True},
    ]
    bars = bars_from_exdata(raw, symbol="BTC/USDT")
    assert len(bars) == 1
    assert bars[0].ts == 1000

    aligned = align_bars_by_ts({
        "A": [_bar(0, "10", "11", "9", "10", symbol="A"), _bar(1, "10", "11", "9", "10", symbol="A")],
        "B": [_bar(1, "20", "21", "19", "20", symbol="B"), _bar(2, "20", "21", "19", "20", symbol="B")],
    })
    assert [b.ts for b in aligned["A"]] == [bars_ts := _bar(1, "10", "11", "9", "10").ts]
    assert [b.ts for b in aligned["B"]] == [bars_ts]


# --------------------------------------------------------------------------- #
# 2. 精度、最小下单量与 post_only 拒单
# --------------------------------------------------------------------------- #

def test_precision_and_post_only_rejection():
    bars = [_bar(0, "100", "101", "99", "100")]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            # post_only 买单价格 >= 100 必拒
            with pytest.raises(GridOrderRejected) as exc1:
                ctx.buy_limit(bar.symbol, Decimal("1"), Decimal("100"), post_only=True)
            assert exc1.value.payload.get("reason") == "post_only"

            # 低于最小名义额 5 USDT 必拒
            with pytest.raises(GridOrderRejected) as exc2:
                ctx.buy_limit(bar.symbol, Decimal("0.01"), Decimal("90"), post_only=True)
            assert exc2.value.payload.get("reason") == "min_notional"

            # 正常挂单成功且按 tick/step 量化
            ord_res = ctx.buy_limit(bar.symbol, Decimal("1.2349"), Decimal("90.14"), post_only=True)
            assert ord_res.amount == Decimal("1.234")
            assert ord_res.price == Decimal("90.1")

            # 重复 client_id 挂单被拒
            ctx.buy_limit(bar.symbol, Decimal("1"), Decimal("89"), post_only=True, client_id="dup1")
            with pytest.raises(GridOrderRejected) as exc3:
                ctx.buy_limit(bar.symbol, Decimal("1"), Decimal("88"), post_only=True, client_id="dup1")
            assert exc3.value.payload.get("reason") == "duplicate_client_id"

    BacktestEngine({"BTC/USDT": _spot_inst()}).run(S(), {"BTC/USDT": bars})


# --------------------------------------------------------------------------- #
# 3. 现货账务、冻结释放、FIFO RoundTrip
# --------------------------------------------------------------------------- #

def test_spot_accounting_and_round_trips():
    bars = [
        _bar(0, "100", "101", "99", "100"),
        _bar(1, "100", "100", "89", "95"),
        _bar(2, "95", "112", "94", "110"),
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == bars[0].ts:
                ctx.buy_limit(bar.symbol, Decimal("2"), Decimal("90"), post_only=True)
            elif bar.ts == bars[1].ts:
                # 应已成交 2 BTC @ 90，挂卖 2 BTC @ 110
                assert ctx.balance("BTC").free == Decimal("2.000")
                ctx.sell_limit(bar.symbol, Decimal("2"), Decimal("110"), post_only=True)

    cfg = BacktestConfig(
        initial_cash=Decimal("1000"),
        fee_schedule=FeeSchedule(maker_rate=Decimal("0.001"), taker_rate=Decimal("0.002")),
    )
    res = BacktestEngine({"BTC/USDT": _spot_inst()}, cfg).run(S(), {"BTC/USDT": bars})

    # Buy: 2 * 90 = 180, fee = 0.18
    # Sell: 2 * 110 = 220, fee = 0.22
    # Net profit = (220 - 180) - (0.18 + 0.22) = 39.60
    assert res.metrics.total_fills == 2
    assert res.metrics.total_round_trips == 1
    assert res.round_trips[0].net_pnl == Decimal("39.600")
    assert res.metrics.final_equity == Decimal("1039.600")
    assert res.metrics.total_fees_quote == Decimal("0.400")
    assert res.metrics.win_rate == Decimal("1")


# --------------------------------------------------------------------------- #
# 4. 撮合模式：STRICT_CROSS / 跳空成交 / 成交量参与率上限
# --------------------------------------------------------------------------- #

def test_strict_cross_vs_touch_and_gap_fill():
    bars = [
        _bar(0, "100", "101", "99", "100"),
        _bar(1, "100", "100", "95", "98"),  # low == 95
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == bars[0].ts:
                ctx.buy_limit(bar.symbol, Decimal("1"), Decimal("95"), post_only=True)

    # STRICT_CROSS: low == 95 不成交
    cfg_strict = BacktestConfig(
        fill_config=FillConfig(limit_fill_mode=LimitFillMode.STRICT_CROSS)
    )
    res_strict = BacktestEngine({"BTC/USDT": _spot_inst()}, cfg_strict).run(S(), {"BTC/USDT": bars})
    assert res_strict.metrics.total_fills == 0

    # TOUCH: low == 95 成交
    cfg_touch = BacktestConfig(
        fill_config=FillConfig(limit_fill_mode=LimitFillMode.TOUCH)
    )
    res_touch = BacktestEngine({"BTC/USDT": _spot_inst()}, cfg_touch).run(S(), {"BTC/USDT": bars})
    assert res_touch.metrics.total_fills == 1

    # 跳空低开：挂 95，下一根 open=90，按 90 成交（更优价格）
    gap_bars = [
        _bar(0, "100", "101", "99", "100"),
        _bar(1, "90", "92", "89", "91"),
    ]
    res_gap = BacktestEngine({"BTC/USDT": _spot_inst()}, cfg_touch).run(S(), {"BTC/USDT": gap_bars})
    assert res_gap.fills[0].price == Decimal("90")


def test_volume_participation_cap_partial_fill():
    bars = [
        _bar(0, "100", "101", "99", "100", v="100"),
        _bar(1, "100", "100", "90", "95", v="10"),   # 10 * 0.2 = 2
        _bar(2, "95", "96", "90", "92", v="20"),     # 20 * 0.2 = 4 -> total 5
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == bars[0].ts:
                ctx.buy_limit(bar.symbol, Decimal("5"), Decimal("95"), post_only=True)

    cfg = BacktestConfig(
        initial_cash=Decimal("1000"),
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0")),
        fill_config=FillConfig(volume_participation_cap=Decimal("0.2")),
    )
    res = BacktestEngine({"BTC/USDT": _spot_inst()}, cfg).run(S(), {"BTC/USDT": bars})
    assert len(res.fills) == 2
    assert res.fills[0].amount == Decimal("2")
    assert res.fills[1].amount == Decimal("3")


# --------------------------------------------------------------------------- #
# 5. 永续合约：线性/反向盈亏、资金费率（非 8h 周期）、强平
# --------------------------------------------------------------------------- #

def test_futures_linear_funding_and_flip():
    sym = "BTC/USDT:USDT"
    bars = [
        _bar(0, "100", "101", "99", "100", symbol=sym),
        _bar(1, "100", "112", "99", "110", symbol=sym),
        _bar(2, "110", "111", "95", "100", symbol=sym),
    ]
    # 4 小时资金费率结算（非硬编码 8h）
    funding = [
        FundingEvent(ts=bars[1].ts, symbol=sym, rate=Decimal("0.01")),  # 多头支付 1%
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == bars[0].ts:
                ctx.buy_market(sym, Decimal("2"))  # 2 BTC @ 100
            elif bar.ts == bars[1].ts:
                # 卖出 3 BTC @ 110：平掉 2 多头（赚 20）并反手开 1 空头 @ 110
                ctx.sell_market(sym, Decimal("3"))

    cfg = BacktestConfig(
        initial_cash=Decimal("1000"),
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0")),
    )
    res = BacktestEngine(
        {sym: _fut_inst(sym)},
        cfg,
        funding_events={sym: funding},
    ).run(S(), {sym: bars})

    # bar 1 结算资金费（P0-13: evt.ts == bar.ts 使用 bar.open=100 消除 1 根 K 线前视）：多头 2 * 100 * 0.01 = 2.0
    # bar 1 平多赚 (110 - 100) * 2 = 20
    # bar 2 收盘 100，空头 1 @ 110 浮盈 (110 - 100) * 1 = 10
    # 总权益 = 1000 - 2.0 + 20 + 10 = 1028.0
    assert res.metrics.total_funding_quote == Decimal("2.00")
    assert res.metrics.final_equity == Decimal("1028.00")


def test_futures_inverse_coinm_pnl():
    sym = "BTC/USD:BTC"
    inst = _fut_inst(sym, is_inverse=True, ct_val="100")
    bars = [
        _bar(0, "50000", "50500", "49500", "50000", symbol=sym),
        _bar(1, "50000", "100000", "50000", "100000", symbol=sym),
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == bars[0].ts:
                ctx.buy_market(sym, Decimal("1"))  # 1 张 = 100 USD @ 50000 = 0.002 BTC

    cfg = BacktestConfig(
        initial_cash=Decimal("1"),
        quote_currency="BTC",
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0")),
    )
    res = BacktestEngine({sym: inst}, cfg).run(S(), {sym: bars})
    # 100 * (1/50000 - 1/100000) = +0.001 BTC
    assert res.metrics.final_equity == Decimal("1.001")


def test_futures_liquidation_on_bar_low():
    sym = "BTC/USDT:USDT"
    inst = _fut_inst(sym, leverage="10", mmr="0.05")
    bars = [
        _bar(0, "100", "101", "99", "100", symbol=sym),
        # 10x 多头 10 份 @ 100，初始保证金 100，强平触发
        _bar(1, "100", "100", "85", "92", symbol=sym),
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == bars[0].ts:
                ctx.buy_market(sym, Decimal("10"))

    cfg = BacktestConfig(
        initial_cash=Decimal("105"),
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0.001")),
    )
    res = BacktestEngine({sym: inst}, cfg).run(S(), {sym: bars})
    assert res.metrics.liquidation_count == 1
    assert res.liquidations[0].liquidation_price == Decimal("85")
    # 逐仓只亏损该仓位 IM=100 与开仓手续费 1，剩余 4 USDT 自由余额
    assert res.metrics.final_equity == Decimal("4.00000")


# --------------------------------------------------------------------------- #
# 6. BacktestExchangeAdapter 异步契约一致性
# --------------------------------------------------------------------------- #

def test_async_adapter_parity():
    sym = "BTC/USDT"
    bars = [
        _bar(0, "100", "101", "99", "100", symbol=sym),
        _bar(1, "100", "102", "94", "101", symbol=sym),
    ]

    class AsyncStrat(BacktestStrategy):
        async def on_bar(self, ctx: BacktestContext, bar: Bar):
            prec = await ctx.adapter.market_precision(sym)
            assert prec.price_tick == Decimal("0.1")
            if bar.ts == bars[0].ts:
                res = await ctx.adapter.create_order(
                    OrderRequest(symbol=sym, side=Side.BUY, qty=Decimal("1"), price=Decimal("95"), post_only=True)
                )
                assert res.status is OrderStatus.OPEN
                opens = await ctx.adapter.fetch_open_orders(sym)
                assert len(opens) == 1
                with pytest.raises(GridNotSupported):
                    await ctx.adapter.watch_ticker(sym)
            else:
                trades = await ctx.adapter.fetch_my_trades(sym)
                assert len(trades) == 1

    res = BacktestEngine({"BTC/USDT": _spot_inst()}).run(AsyncStrat(), {sym: bars})
    assert res.metrics.total_fills == 1


# --------------------------------------------------------------------------- #
# 7. JSON 往返序列化与 exdata 规格转换
# --------------------------------------------------------------------------- #

def test_json_roundtrip_and_instrument_from_exdata(tmp_path: Path):
    bars = [_bar(0, "100.1", "105.2", "99.3", "102.4", v="12.345")]
    p = tmp_path / "bars.json"
    bars_to_json(bars, p)
    loaded = bars_from_json(p)
    assert loaded == bars

    inst = instrument_from_exdata(
        {
            "exchange": "okx",
            "market_type": "futures",
            "base": "BTC",
            "quote": "USDT",
            "settle": "USDT",
            "tick_size": 0.1,
            "step_size": 0.01,
            "min_notional": 5,
            "min_qty": 0.01,
            "contract_value": 0.01,
            "contract_type": "linear",
        },
        tiers_payload={
            "tiers": [
                {"max_notional": 100000, "maintenance_margin_rate": 0.004},
                {"max_notional": 500000, "maintenance_margin_rate": 0.01},
            ]
        },
        leverage=Decimal("5"),
    )
    assert inst.mmr_for_notional(Decimal("50000")) == Decimal("0.004")
    assert inst.mmr_for_notional(Decimal("200000")) == Decimal("0.01")


def test_empty_bars_graceful():
    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            pass

    res = BacktestEngine({"BTC/USDT": _spot_inst()}).run(S(), {"BTC/USDT": []})
    assert res.metrics.bars_processed == 0
    assert res.metrics.total_return == Decimal("0")
    assert res.metrics.max_drawdown == Decimal("0")


# --------------------------------------------------------------------------- #
# 8. 回归测试：极端收益溢出、借币净值/计息、逐仓强平、跳空路径、多标的
# --------------------------------------------------------------------------- #

def test_short_duration_high_return_no_overflow():
    """短周期高收益回测不得在计算年化收益率时触发 OverflowError。"""
    sym = "BTC/USDT"
    bars = [
        _bar(0, "100", "100", "100", "100", symbol=sym),
        _bar(1, "100", "120", "100", "120", symbol=sym),
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            assert ctx.history(sym, limit=0) == []
            if bar.ts == bars[0].ts:
                ctx.buy_market(sym, Decimal("5"))

    cfg = BacktestConfig(
        initial_cash=Decimal("1000"),
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0")),
    )
    res = BacktestEngine({sym: _spot_inst(sym)}, cfg).run(S(), {sym: bars})
    assert res.metrics.total_return == Decimal("100")
    assert res.metrics.annualized_return_pct is None


def test_margin_borrow_net_equity_and_interest_accrual():
    """借币不虚增净值，且按小时计息可通过 fetch_borrow_interest 查询。"""
    sym = "BTC/USDT"
    bars = [
        _bar(0, "100", "100", "100", "100", symbol=sym),
        _bar(1, "100", "100", "100", "100", symbol=sym),
        _bar(2, "100", "100", "100", "100", symbol=sym),
    ]

    class S(BacktestStrategy):
        async def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == bars[0].ts:
                await ctx.adapter.margin_borrow("USDT", Decimal("500"), sym)
                # 借币 500 后，净值仍应为 1000
                assert ctx.equity() == Decimal("1000")
                info = await ctx.adapter.fetch_margin_info(sym)
                assert info.debt_quote == Decimal("500")
                assert info.debt_base == Decimal("0")
            elif bar.ts == bars[2].ts:
                recs = await ctx.adapter.fetch_borrow_interest(sym)
                assert len(recs) == 2
                assert sum(r.amount for r in recs) == Decimal("1.000500")

    cfg = BacktestConfig(
        initial_cash=Decimal("1000"),
        borrow_rate_hourly=Decimal("0.001"),
    )
    res = BacktestEngine({sym: _spot_inst(sym)}, cfg).run(S(), {sym: bars})
    assert res.metrics.final_equity == Decimal("998.999500")


def test_isolated_liquidation_with_large_wallet_and_short_high():
    """逐仓强平只看该仓位分配的初始保证金，且空头在 bar.high 触发强平。"""
    sym = "BTC/USDT:USDT"
    inst = _fut_inst(sym, leverage="10", mmr="0.05")
    bars = [
        _bar(0, "100", "101", "99", "100", symbol=sym),
        # 空头 10 份 @ 100（IM=100），bar 1 冲高到 115 触发逐仓强平
        _bar(1, "100", "115", "99", "102", symbol=sym),
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == bars[0].ts:
                ctx.sell_market(sym, Decimal("10"))

    cfg = BacktestConfig(
        initial_cash=Decimal("10000"),
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0.001")),
    )
    res = BacktestEngine({sym: inst}, cfg).run(S(), {sym: bars})
    assert res.metrics.liquidation_count == 1
    assert res.liquidations[0].side == "short"
    assert res.liquidations[0].liquidation_price == Decimal("115")
    # 逐仓最多亏损该仓位 IM=100 与开仓手续费 1，账户剩余 9899
    assert res.metrics.final_equity == Decimal("9899.00000")


def test_gap_open_fill_under_ohlc_and_spot_roundtrip_ts():
    """开盘跳空穿过的买单即使在 OHLC 路径下也应按 bar.open 成交，且 Spot RoundTrip 记录成交时间戳。"""
    sym = "BTC/USDT"
    bars = [
        _bar(0, "105", "106", "104", "105", symbol=sym),
        # 开盘直接跳空到 100（< 挂单价 102），随后先涨到 110 再回落
        _bar(1, "100", "110", "100", "108", symbol=sym),
        _bar(2, "108", "112", "107", "110", symbol=sym),
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == bars[0].ts:
                ctx.buy_limit(sym, Decimal("1"), Decimal("102"), post_only=True)
            elif bar.ts == bars[1].ts:
                ctx.sell_limit(sym, Decimal("1"), Decimal("111"), post_only=True)

    cfg = BacktestConfig(
        initial_cash=Decimal("1000"),
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0")),
        fill_config=FillConfig(intra_bar_path=IntraBarPath.OHLC),
    )
    res = BacktestEngine({sym: _spot_inst(sym)}, cfg).run(S(), {sym: bars})
    assert len(res.fills) == 2
    assert res.fills[0].price == Decimal("100")
    assert len(res.round_trips) == 1
    assert res.round_trips[0].entry_ts == bars[1].ts
    assert res.round_trips[0].exit_ts == bars[2].ts


def test_initial_balances_base_valuation_and_spread_slippage():
    """初始持仓包含现货基础币时 initial_equity 不虚低，且 spread/slippage 扣减正确。"""
    sym = "BTC/USDT"
    bars = [
        _bar(0, "100", "100", "100", "100", symbol=sym),
        _bar(1, "100", "100", "100", "100", symbol=sym),
    ]

    class S(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == bars[0].ts:
                ctx.buy_market(sym, Decimal("1"))

    cfg = BacktestConfig(
        initial_balances={"BTC": Decimal("1"), "USDT": Decimal("1000")},
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0")),
        fill_config=FillConfig(spread_bp=Decimal("20"), taker_slippage_bp=Decimal("10")),
    )
    res = BacktestEngine({sym: _spot_inst(sym)}, cfg).run(S(), {sym: bars})
    # 初始净值 = 1000 + 1 * 100 = 1100
    assert res.metrics.initial_equity == Decimal("1100")
    # 买 1 BTC：ask = 100 * 1.001 = 100.1, exec = 100.1 * 1.001 = 100.2001
    assert res.fills[0].price == Decimal("100.2001")
    assert res.metrics.total_slippage_quote == Decimal("0.2001")
    assert res.metrics.final_equity == Decimal("1099.7999")


def test_futures_contract_size_min_notional_and_next_open_spot_cap():
    """合约 min_notional 应按 contract_size 折算，且纯现货 NEXT_OPEN 跳空高开不出现负余额。"""
    fut_sym = "DOGE/USDT:USDT"
    fut_inst = InstrumentConfig(
        symbol=fut_sym,
        exchange="okx",
        market_type="futures",
        precision=MarketPrecision(
            amount_step=Decimal("1"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            contract_size=Decimal("10"),
            min_amount=Decimal("1"),
        ),
        leverage=Decimal("5"),
        margin_mode=MarginMode.CROSS,
    )
    fut_bars = [_bar(0, "0.5", "0.6", "0.4", "0.5", symbol=fut_sym)]

    class FutStrat(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            # 1 张 * 10 * 0.5 = 5 >= min_notional(5)，应放行
            res = ctx.buy_limit(fut_sym, Decimal("1"), Decimal("0.5"), post_only=False)
            assert res.amount == Decimal("1")

    BacktestEngine({fut_sym: fut_inst}).run(FutStrat(), {fut_sym: fut_bars})

    spot_sym = "BTC/USDT"
    spot_bars = [
        _bar(0, "100", "100", "100", "100", symbol=spot_sym),
        _bar(1, "150", "150", "150", "150", symbol=spot_sym),
    ]

    class SpotGapStrat(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar):
            if bar.ts == spot_bars[0].ts:
                ctx.buy_market(spot_sym, Decimal("1"))

    cfg = BacktestConfig(
        initial_cash=Decimal("100"),
        fee_schedule=FeeSchedule(Decimal("0"), Decimal("0")),
        fill_config=FillConfig(market_fill_timing=MarketFillTiming.NEXT_OPEN),
    )
    res = BacktestEngine({spot_sym: _spot_inst(spot_sym)}, cfg).run(SpotGapStrat(), {spot_sym: spot_bars})
    # 100 USDT 在 open=150 时最多买 floor_to_step(100/150, 0.001) = 0.666 BTC
    assert res.fills[0].amount == Decimal("0.666")
    assert res.metrics.final_equity >= Decimal("0")
