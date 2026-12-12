# -*- coding: utf-8 -*-
"""Batch 3A (P2-01 ~ P2-02) 靶向验收与对抗回归测试。

覆盖：
- P2-01:
  1. MarginMode.CROSS 全仓强平累加全账户所有持仓维持保证金；
  2. step_bars 消除 b.close 跨品种前视，改为全品种同步分段（开盘 -> 盘中悲观极值 -> 收盘）联合强平；
  3. 空仓限价开仓后禁止同 bar 直接限价止盈（除非显式开启 allow_same_bar_limit_tp）；
  4. 永续合约未提供 funding_events 时记录告警并打标 funding_unverified=True（现货及有 funding 永续不受影响）。
- P2-02:
  5. GatePolicy 默认强制 min_dsr=0.95、max_pbo=0.35，样本 < 30 返 INSUFFICIENT_SAMPLE；
  6. DSR / CSCV-PBO / INSUFFICIENT_SAMPLE 直接否决 walk_forward 与 overall_verdict，Fail-Closed 阻断 YAML 推荐；
  7. walkforward 回撤门控切换为带成本 oos_stress 的 block_bs.p95_max_dd_pct（不可用时显式降级并标注原因）；
  8. SplitSpec 动态 purge_bars=max(4, p95_holding_bars)（向后兼容显式值）及 embargo_bars 边界隔离；
  9. build_soxl_instrument_and_config 默认 FillConfig.realistic()；
 10. scripts/run_*.py 统一接入 exbacktest.validation.runner 指纹与 compare_validation_runs 基线回归。
"""

from __future__ import annotations

from decimal import Decimal
import json
import logging
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional

import pytest
import yaml

from exbacktest.broker import SimulatedBroker
from exbacktest.engine import BacktestContext, BacktestEngine, BacktestStrategy
from exbacktest.metrics import BacktestMetrics, BacktestResult
from exbacktest.models import (
    BacktestConfig,
    Bar,
    EquityPoint,
    FeeSchedule,
    FillConfig,
    FundingEvent,
    InstrumentConfig,
    IntraBarPath,
    MarketFillTiming,
    RoundTrip,
)
from exbacktest.validation import (
    DAY_MS,
    DSRResult,
    GatePolicy,
    ObjectiveSpec,
    ParamAxis,
    ParamGrid,
    PBOResult,
    SplitMode,
    SplitSpec,
    TimeRange,
    ValidationConfig,
    assemble_validation_report,
    build_cscv_score_matrix,
    finalize_script_validation_run,
    render_candidate_yaml,
    run_walk_forward,
    summarize_backtest_result,
)
from exexec.models import ZERO, MarginMode, MarketPrecision, OrderRequest, Side
from strategies.soxl_common import build_soxl_instrument_and_config

ROOT = Path(__file__).resolve().parents[1]


def _bar(
    idx: int,
    o: str,
    h: str,
    l: str,
    c: str,
    *,
    symbol: str = "BTC/USDT:USDT",
    vol: str = "1000",
    timeframe: str = "1h",
) -> Bar:
    return Bar(
        ts=1_700_000_000_000 + idx * 3_600_000,
        open=Decimal(o),
        high=Decimal(h),
        low=Decimal(l),
        close=Decimal(c),
        volume=Decimal(vol),
        symbol=symbol,
        timeframe=timeframe,
    )


def _fut_inst(
    symbol: str,
    *,
    leverage: str = "10",
    mmr: str = "0.05",
    margin_mode: MarginMode = MarginMode.CROSS,
) -> InstrumentConfig:
    return InstrumentConfig(
        symbol=symbol,
        exchange="binance",
        market_type="futures",
        precision=MarketPrecision(
            amount_step=Decimal("0.01"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
            min_amount=Decimal("0.01"),
        ),
        leverage=Decimal(leverage),
        margin_mode=margin_mode,
        maintenance_margin_rate=Decimal(mmr),
    )


def _make_fake_result(
    *,
    return_pct: float,
    max_dd_pct: float,
    pf: float,
    round_trips: int,
    rt_pnls: List[float],
    bar_returns: Optional[List[float]] = None,
    initial_equity: float = 10000.0,
) -> BacktestResult:
    init_eq = Decimal(str(initial_equity))
    ret_dec = Decimal(str(return_pct))
    dd_dec = Decimal(str(max_dd_pct))
    final_eq = init_eq * (Decimal("1") + ret_dec / Decimal("100"))
    metrics = BacktestMetrics(
        initial_equity=init_eq,
        final_equity=final_eq,
        total_return=final_eq - init_eq,
        total_return_pct=ret_dec,
        annualized_return_pct=ret_dec,
        max_drawdown=init_eq * dd_dec / Decimal("100"),
        max_drawdown_pct=dd_dec,
        max_drawdown_duration_bars=5,
        max_drawdown_duration_ms=18_000_000,
        sharpe_ratio=1.5 if return_pct > 0 else -0.5,
        sortino_ratio=2.0 if return_pct > 0 else -0.5,
        calmar_ratio=return_pct / max(max_dd_pct, 1.0),
        total_fills=round_trips * 2,
        total_round_trips=round_trips,
        win_rate=Decimal("0.65"),
        profit_factor=Decimal(str(pf)),
        avg_win=Decimal("100"),
        avg_loss=Decimal("-50"),
        expectancy=Decimal("40"),
        max_consecutive_wins=4,
        max_consecutive_losses=2,
        total_fees_quote=Decimal("20"),
        total_funding_quote=ZERO,
        total_slippage_quote=Decimal("5"),
        turnover_quote=Decimal("50000"),
        liquidation_count=0,
        bars_processed=len(bar_returns) + 1 if bar_returns else 200,
        periods_per_year=2190,
    )
    rts = [
        RoundTrip(
            symbol="TEST/USDT:USDT",
            side=Side.BUY,
            entry_ts=1_000_000 + i * 3_600_000,
            exit_ts=1_000_000 + (i + 1) * 3_600_000,
            entry_price=Decimal("100"),
            exit_price=Decimal("100") + Decimal(str(p)),
            qty=Decimal("1"),
            gross_pnl=Decimal(str(p)),
            fees=ZERO,
            net_pnl=Decimal(str(p)),
        )
        for i, p in enumerate(rt_pnls)
    ]
    curve: List[EquityPoint] = []
    if bar_returns:
        eq = initial_equity
        peak = eq
        t0 = 1_700_000_000_000
        curve.append(
            EquityPoint(
                ts=t0,
                equity=Decimal(f"{eq:.6f}"),
                cash=Decimal(f"{eq:.6f}"),
                unrealized_pnl=ZERO,
                realized_pnl=ZERO,
                fees_paid=ZERO,
                funding_paid=ZERO,
                drawdown_pct=ZERO,
            )
        )
        for idx, r in enumerate(bar_returns, start=1):
            eq = max(1.0, eq * (1.0 + r))
            peak = max(peak, eq)
            dd = (peak - eq) / peak * 100.0
            curve.append(
                EquityPoint(
                    ts=t0 + idx * 3_600_000,
                    equity=Decimal(f"{eq:.6f}"),
                    cash=Decimal(f"{eq:.6f}"),
                    unrealized_pnl=ZERO,
                    realized_pnl=ZERO,
                    fees_paid=ZERO,
                    funding_paid=ZERO,
                    drawdown_pct=Decimal(f"{dd:.6f}"),
                )
            )
    return BacktestResult(
        metrics=metrics,
        equity_curve=curve,
        fills=[],
        round_trips=rts,
        liquidations=[],
    )


# ---------------------------------------------------------------------------
# P2-01 测试
# ---------------------------------------------------------------------------


class TestP201BrokerHardening:
    def test_p2_01_cross_margin_liquidation_accumulates_all_positions_mmr(self) -> None:
        """全仓模式下必须累加全账户所有持仓 MMR，杜绝多品种并发低估维持保证金。"""
        sym_a = "BTC/USDT:USDT"
        sym_b = "ETH/USDT:USDT"
        inst_a = _fut_inst(sym_a, leverage="10", mmr="0.05", margin_mode=MarginMode.CROSS)
        inst_b = _fut_inst(sym_b, leverage="10", mmr="0.05", margin_mode=MarginMode.CROSS)

        # 初始资金 240，无手续费：
        # 开仓 BTC 10 @ 100 (名义 1000, MM=50) + ETH 10 @ 100 (名义 1000, MM=50)，总 MM=100
        # 下一根 bar: BTC 跌到 85 (uPnL=-150, 名义 850, MM=42.5), ETH 保持 100 (uPnL=0, 名义 1000, MM=50)
        # 账户总权益 = 240 - 150 = 90
        # 若只算 BTC 自身 MM (42.5): 90 > 42.5 (漏报强平!)
        # 正确全仓总 MM = 42.5 + 50 = 92.5 >= 90 -> 必须触发强平!
        broker = SimulatedBroker(
            {sym_a: inst_a, sym_b: inst_b},
            BacktestConfig(
                initial_cash=Decimal("240"),
                fee_schedule=FeeSchedule(ZERO, ZERO),
            ),
            funding_events={
                sym_a: [FundingEvent(ts=1_700_000_000_000, symbol=sym_a, rate=ZERO)],
                sym_b: [FundingEvent(ts=1_700_000_000_000, symbol=sym_b, rate=ZERO)],
            },
        )
        broker.step_bars([
            _bar(0, "100", "100", "100", "100", symbol=sym_a),
            _bar(0, "100", "100", "100", "100", symbol=sym_b),
        ])
        broker.submit_market_order(sym_a, Side.BUY, Decimal("10"))
        broker.submit_market_order(sym_b, Side.BUY, Decimal("10"))

        broker.step_bars([
            _bar(1, "100", "100", "85", "85", symbol=sym_a),
            _bar(1, "100", "100", "100", "100", symbol=sym_b),
        ])
        assert len(broker.liquidations) >= 1
        assert broker.liquidations[0].maintenance_margin >= Decimal("92.5")

    def test_p2_01_step_bars_eliminates_cross_symbol_close_lookahead(self) -> None:
        """step_bars 严禁预写 b.close：B 盘中下跌但收盘暴涨时，绝不能用 B.close 拯救盘中爆仓。"""
        sym_a = "BTC/USDT:USDT"
        sym_b = "ETH/USDT:USDT"
        inst_a = _fut_inst(sym_a, leverage="10", mmr="0.05", margin_mode=MarginMode.CROSS)
        inst_b = _fut_inst(sym_b, leverage="10", mmr="0.05", margin_mode=MarginMode.CROSS)

        # 初始资金 240，开 BTC 10 @ 100 + ETH 10 @ 100
        # Bar 1:
        #   BTC: O=100, H=100, L=90, C=90 (悲观 uPnL=-100, MM=45)
        #   ETH: O=100, H=140, L=90, C=140 (开盘 100，盘中最低跌到 90，收盘暴涨至 140)
        # 若用旧逻辑预写 ETH.close=140 (+400 浮盈)，则 equity=540 绝不强平（前视漏洞！）；
        # 在同步盘中悲观极值 (BTC=90, ETH=90) 下：
        #   equity = 240 - 100 - 100 = 40 <= total_mm (45 + 45 = 90) -> 必须触发联合强平！
        broker = SimulatedBroker(
            {sym_a: inst_a, sym_b: inst_b},
            BacktestConfig(
                initial_cash=Decimal("240"),
                fee_schedule=FeeSchedule(ZERO, ZERO),
            ),
            funding_events={
                sym_a: [FundingEvent(ts=1_700_000_000_000, symbol=sym_a, rate=ZERO)],
                sym_b: [FundingEvent(ts=1_700_000_000_000, symbol=sym_b, rate=ZERO)],
            },
        )
        broker.step_bars([
            _bar(0, "100", "100", "100", "100", symbol=sym_a),
            _bar(0, "100", "100", "100", "100", symbol=sym_b),
        ])
        broker.submit_market_order(sym_a, Side.BUY, Decimal("10"))
        broker.submit_market_order(sym_b, Side.BUY, Decimal("10"))

        broker.step_bars([
            _bar(1, "100", "100", "90", "90", symbol=sym_a),
            _bar(1, "100", "140", "90", "140", symbol=sym_b),
        ])
        assert len(broker.liquidations) >= 1

    def test_p2_01_same_bar_flat_limit_entry_forbids_same_bar_limit_tp(self) -> None:
        """空仓限价开仓后，默认禁止在同一根 bar 内直接触发反向限价止盈；开启次级配置后才允许。"""
        sym = "BTC/USDT:USDT"
        inst = _fut_inst(sym, leverage="5", mmr="0.01", margin_mode=MarginMode.CROSS)
        funding = {sym: [FundingEvent(ts=1_700_000_000_000, symbol=sym, rate=ZERO)]}

        # 1) 默认 allow_same_bar_limit_tp=False
        b_strict = SimulatedBroker(
            {sym: inst},
            BacktestConfig(
                initial_cash=Decimal("1000"),
                fee_schedule=FeeSchedule(ZERO, ZERO),
                fill_config=FillConfig(intra_bar_path=IntraBarPath.OLHC),
            ),
            funding_events=funding,
        )
        b_strict.step_bar(_bar(0, "100", "100", "100", "100", symbol=sym))
        # 空仓挂限价开多 @ 95 + 限价止盈 @ 105
        b_strict.submit_order(
            OrderRequest(symbol=sym, side=Side.BUY, qty=Decimal("1"), price=Decimal("95"), post_only=True)
        )
        b_strict.submit_order(
            OrderRequest(symbol=sym, side=Side.SELL, qty=Decimal("1"), price=Decimal("105"), post_only=True)
        )

        # Bar 1: OLHC 路径 O=100 -> L=94 -> H=106 -> C=102
        fills_bar1 = b_strict.step_bar(_bar(1, "100", "106", "94", "102", symbol=sym))
        assert len(fills_bar1) == 1
        assert fills_bar1[0].side is Side.BUY
        assert fills_bar1[0].price == Decimal("95")
        assert len(b_strict.round_trips) == 0
        # 止盈单仍在挂单中，下一根 bar 触及 105 才成交
        assert len(b_strict.get_open_orders(sym)) == 1
        fills_bar2 = b_strict.step_bar(_bar(2, "102", "106", "101", "105", symbol=sym))
        assert len(fills_bar2) == 1
        assert fills_bar2[0].side is Side.SELL
        assert len(b_strict.round_trips) == 1

        # 2) 显式开启 allow_same_bar_limit_tp=True 允许同 bar 成交
        b_sub = SimulatedBroker(
            {sym: inst},
            BacktestConfig(
                initial_cash=Decimal("1000"),
                fee_schedule=FeeSchedule(ZERO, ZERO),
                fill_config=FillConfig(
                    intra_bar_path=IntraBarPath.OLHC,
                    allow_same_bar_limit_tp=True,
                ),
            ),
            funding_events=funding,
        )
        b_sub.step_bar(_bar(0, "100", "100", "100", "100", symbol=sym))
        b_sub.submit_order(
            OrderRequest(symbol=sym, side=Side.BUY, qty=Decimal("1"), price=Decimal("95"), post_only=True)
        )
        b_sub.submit_order(
            OrderRequest(symbol=sym, side=Side.SELL, qty=Decimal("1"), price=Decimal("105"), post_only=True)
        )
        fills_sub = b_sub.step_bar(_bar(1, "100", "106", "94", "102", symbol=sym))
        assert len(fills_sub) == 2
        assert len(b_sub.round_trips) == 1

    def test_p2_01_perpetual_missing_funding_marks_unverified_and_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """永续合约未提供 funding_events 时告警并打标 funding_unverified=True；有 funding 或现货为 False。"""
        sym_fut = "BTC/USDT:USDT"
        sym_spot = "BTC/USDT"
        fut_inst = _fut_inst(sym_fut)
        spot_inst = InstrumentConfig(
            symbol=sym_spot,
            exchange="binance",
            market_type="spot",
            margin_mode=MarginMode.SPOT,
        )

        class NoopStrat(BacktestStrategy):
            def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
                pass

        bars_fut = [_bar(0, "100", "101", "99", "100", symbol=sym_fut)]
        bars_spot = [_bar(0, "100", "101", "99", "100", symbol=sym_spot)]

        # 1) 永续无 funding_events -> 告警 + funding_unverified=True
        with caplog.at_level(logging.WARNING, logger="exbacktest.broker"):
            res_unverified = BacktestEngine({sym_fut: fut_inst}).run(
                NoopStrat(), {sym_fut: bars_fut}
            )
        assert getattr(res_unverified, "funding_unverified", False) is True
        assert getattr(res_unverified, "metadata", {}).get("funding_unverified") is True
        assert sym_fut in getattr(res_unverified, "metadata", {}).get("funding_unverified_symbols", [])
        assert any("funding_unverified=True" in rec.message for rec in caplog.records)

        # 2) 永续传入 funding_events -> funding_unverified=False
        res_verified = BacktestEngine(
            {sym_fut: fut_inst},
            funding_events={sym_fut: [FundingEvent(ts=bars_fut[0].ts, symbol=sym_fut, rate=Decimal("0.0001"))]},
        ).run(NoopStrat(), {sym_fut: bars_fut})
        assert getattr(res_verified, "funding_unverified", True) is False
        assert getattr(res_verified, "metadata", {}).get("funding_unverified") is False

        # 3) 现货无 funding_events -> funding_unverified=False
        res_spot = BacktestEngine({sym_spot: spot_inst}).run(
            NoopStrat(), {sym_spot: bars_spot}
        )
        assert getattr(res_spot, "funding_unverified", True) is False
        assert getattr(res_spot, "metadata", {}).get("funding_unverified") is False


# ---------------------------------------------------------------------------
# P2-02 测试
# ---------------------------------------------------------------------------


class TestP202ValidationGateHardening:
    def test_p2_02_gate_policy_defaults_and_insufficient_sample(self) -> None:
        gate = GatePolicy()
        assert gate.min_dsr == 0.95
        assert gate.max_pbo == 0.35
        assert gate.min_stat_samples == 30

        ok_insuff, reasons_insuff = gate.check_robustness(
            dsr_prob=0.99, pbo=0.05, sample_count=29
        )
        assert ok_insuff is False
        assert any("INSUFFICIENT_SAMPLE" in r for r in reasons_insuff)

        ok_pass, reasons_pass = gate.check_robustness(
            dsr_prob=0.96, pbo=0.20, sample_count=30
        )
        assert ok_pass is True and reasons_pass == []

        ok_bad_dsr, reasons_bad_dsr = gate.check_robustness(
            dsr_prob=0.80, pbo=0.10, sample_count=40
        )
        assert ok_bad_dsr is False
        assert any("dsr=" in r for r in reasons_bad_dsr)

        ok_bad_pbo, reasons_bad_pbo = gate.check_robustness(
            dsr_prob=0.98, pbo=0.45, sample_count=40
        )
        assert ok_bad_pbo is False
        assert any("pbo=" in r for r in reasons_bad_pbo)

    def test_p2_02_split_spec_dynamic_purge_bars_and_embargo_bars(self) -> None:
        # 动态计算 max(4, p95_holding_bars)
        s_dyn_high = SplitSpec(p95_holding_bars=12, embargo_bars=3)
        assert s_dyn_high.purge_bars == 12
        assert s_dyn_high.embargo_bars == 3

        s_dyn_low = SplitSpec(p95_holding_bars=2)
        assert s_dyn_low.purge_bars == 4

        # 向后兼容显式传入值
        s_explicit = SplitSpec(purge_bars=6, embargo_bars=2)
        assert s_explicit.purge_bars == 6
        assert s_explicit.embargo_bars == 2

        t0 = 1_700_000_000_000
        t_end = t0 + 220 * DAY_MS
        bar_ms = 3_600_000
        folds = s_explicit.generate_folds(t0, t_end, bar_ms)
        assert len(folds) >= 3
        for idx, f in enumerate(folds):
            assert f.purge_ms == 6 * bar_ms
            assert f.embargo_ms == 2 * bar_ms
            assert f.oos_window.eval_start_ts == f.is_window.eval_end_ts + 6 * bar_ms
            if idx > 0:
                assert f.oos_window.eval_start_ts >= folds[idx - 1].oos_window.eval_end_ts + 2 * bar_ms

        # CSCV 切片矩阵边界 Purge + Embargo 隔离
        rng = random.Random(7)
        c0 = [rng.gauss(0.002, 0.01) for _ in range(80)]
        c1 = [rng.gauss(0.0, 0.01) for _ in range(80)]
        mat = build_cscv_score_matrix([c0, c1], n_slices=4, purge_bars=2, embargo_bars=2)
        assert len(mat) == 2 and len(mat[0]) == 4
        # 若 purge + embargo 吞没切片导致有效长度 < 2，返回空矩阵
        assert build_cscv_score_matrix([c0, c1], n_slices=4, purge_bars=10, embargo_bars=10) == []

    def test_p2_02_walkforward_block_bs_uses_oos_stress_and_degrades_explicitly(self) -> None:
        t0 = 1_700_000_000_000
        t_end = t0 + 190 * DAY_MS
        bar_ms = 3_600_000
        folds = SplitSpec(
            mode=SplitMode.ROLLING_WF,
            is_days=60,
            oos_days=30,
            step_days=30,
            warmup_days=30,
            purge_bars=4,
            embargo_bars=2,
        ).generate_folds(t0, t_end, bar_ms)
        grid = ParamGrid((ParamAxis("x", (1, 2, 3)),))

        # 1) oos_std 交易平稳低回撤，但带成本 oos_stress 连亏回撤大 -> block_bootstrap 必须基于 oos_stress 并触发回撤告警
        def stress_heavy_dd_eval(params: Dict[str, Any], win: TimeRange, stress: bool) -> BacktestResult:
            if stress:
                pnls = [-900.0, -900.0, -900.0, 1200.0, 1200.0, 1000.0] * 2
            else:
                pnls = [250.0, -50.0, 250.0, -50.0, 250.0, -50.0] * 2
            return _make_fake_result(
                return_pct=15.0 if stress else 25.0,
                max_dd_pct=15.0,
                pf=1.6,
                round_trips=12,
                rt_pnls=pnls,
            )

        wf_stress = run_walk_forward(
            grid=grid,
            folds=folds,
            evaluator=stress_heavy_dd_eval,
            gate=GatePolicy(
                min_round_trips=5,
                max_drawdown_pct=Decimal("25"),
                min_dsr=None,
                max_pbo=None,
            ),
            objective=ObjectiveSpec(),
            is_min_round_trips=5,
            oos_min_round_trips=5,
            mc_iterations=200,
            mc_seed=42,
        )
        assert wf_stress.block_bootstrap is not None
        assert wf_stress.monte_carlo is not None
        assert wf_stress.block_bootstrap.p95_max_dd_pct > wf_stress.monte_carlo.p95_max_dd_pct
        assert wf_stress.verdict == "WARN"
        assert any("oos_stress" in r for r in wf_stress.verdict_reasons)

        # 2) oos_stress 无交易样本导致 block_bs 不可用 -> 显式降级并标注原因
        def empty_stress_rt_eval(params: Dict[str, Any], win: TimeRange, stress: bool) -> BacktestResult:
            return _make_fake_result(
                return_pct=12.0,
                max_dd_pct=10.0,
                pf=1.5,
                round_trips=10,
                rt_pnls=[] if stress else [200.0, -50.0] * 5,
            )

        wf_deg = run_walk_forward(
            grid=grid,
            folds=folds,
            evaluator=empty_stress_rt_eval,
            gate=GatePolicy(
                min_round_trips=5,
                max_drawdown_pct=Decimal("40"),
                min_dsr=None,
                max_pbo=None,
            ),
            objective=ObjectiveSpec(),
            is_min_round_trips=5,
            oos_min_round_trips=5,
            mc_iterations=100,
        )
        assert wf_deg.block_bootstrap is None
        assert wf_deg.dd_gate_degraded_reason is not None
        assert any("block_bs 不可用" in r for r in wf_deg.verdict_reasons)

    def test_p2_02_dsr_pbo_and_insufficient_sample_veto_overall_verdict(self) -> None:
        grid = ParamGrid((ParamAxis("x", (1, 2)),))
        win = TimeRange("FULL", 100_000, 200_000, 50_000)
        obj = ObjectiveSpec()
        gate = GatePolicy(min_round_trips=5)  # 默认 min_dsr=0.95, max_pbo=0.35, min_stat_samples=30

        def _build_report(
            *,
            rt_count: int,
            dsr_prob: float,
            pbo: float,
        ) -> Any:
            ev_std = summarize_backtest_result(
                coords=(0,),
                params={"x": 1},
                window_name="FULL",
                mode="standard",
                result=_make_fake_result(
                    return_pct=40.0,
                    max_dd_pct=10.0,
                    pf=2.0,
                    round_trips=rt_count,
                    rt_pnls=[100.0, -30.0] * max(1, rt_count // 2),
                ),
                gate=gate,
                objective=obj,
                elapsed_sec=0.01,
            )
            ev_str = summarize_backtest_result(
                coords=(0,),
                params={"x": 1},
                window_name="FULL",
                mode="stress",
                result=_make_fake_result(
                    return_pct=30.0,
                    max_dd_pct=12.0,
                    pf=1.8,
                    round_trips=rt_count,
                    rt_pnls=[90.0, -35.0] * max(1, rt_count // 2),
                ),
                gate=gate,
                objective=obj,
                elapsed_sec=0.01,
            )
            from exbacktest.validation.runner import StressCheckResult

            rec = StressCheckResult(
                coords=(0,),
                params={"x": 1},
                standard_eval=ev_std,
                stress_eval=ev_str,
                stress_retention_ratio=0.75,
                passed_stress_gate=True,
            )
            return assemble_validation_report(
                strategy_name="TestGate",
                symbol="SOXL/USDT:USDT",
                exec_timeframe="4h",
                full_window=win,
                config=ValidationConfig(grid=grid, gate=gate, objective=obj),
                grid_evals=(ev_std,),
                plateau_candidates=(),
                stress_checks=(rec,),
                ablation=None,
                walk_forward=None,
                rolling_slices=(),
                recommended_candidate=rec,
                overall_verdict="PASS",
                verdict_reasons=("base_pass",),
                dsr=DSRResult(
                    dsr_prob=dsr_prob,
                    z_score=2.0,
                    raw_sharpe=0.3,
                    expected_max_sharpe=0.1,
                    sharpe_std_error=0.08,
                    sample_count=100,
                    n_trials=2,
                    skewness=0.0,
                    excess_kurtosis=0.0,
                    trial_sr_std=0.1,
                ),
                cscv_pbo=PBOResult(
                    pbo=pbo,
                    median_logit=1.0 if pbo < 0.5 else -1.0,
                    prob_oos_loss=0.1,
                    n_candidates=2,
                    n_slices=8,
                    combinations_evaluated=70,
                    total_combinations=70,
                    sampled=False,
                    high_overfit_risk=pbo > 0.5,
                ),
            )

        # 1) 样本不足 (<30) -> 否决为 INSUFFICIENT_SAMPLE，YAML 禁止输出推荐参数
        r_insuff = _build_report(rt_count=20, dsr_prob=0.99, pbo=0.10)
        assert r_insuff.overall_verdict == "INSUFFICIENT_SAMPLE"
        assert any("INSUFFICIENT_SAMPLE" in x for x in r_insuff.verdict_reasons)
        assert yaml.safe_load(render_candidate_yaml(r_insuff))["recommended_params"] is None

        # 2) DSR 不达标 (<0.95) -> 直接否决为 FAIL
        r_bad_dsr = _build_report(rt_count=40, dsr_prob=0.80, pbo=0.10)
        assert r_bad_dsr.overall_verdict == "FAIL"
        assert any("dsr=" in x for x in r_bad_dsr.verdict_reasons)
        assert yaml.safe_load(render_candidate_yaml(r_bad_dsr))["recommended_params"] is None

        # 3) PBO 超标 (>0.35) -> 直接否决为 FAIL
        r_bad_pbo = _build_report(rt_count=40, dsr_prob=0.98, pbo=0.50)
        assert r_bad_pbo.overall_verdict == "FAIL"
        assert any("pbo=" in x for x in r_bad_pbo.verdict_reasons)
        assert yaml.safe_load(render_candidate_yaml(r_bad_pbo))["recommended_params"] is None

        # 4) 样本 >= 30 且 DSR >= 0.95、PBO <= 0.35 -> 保持 PASS 且输出推荐参数
        r_ok = _build_report(rt_count=40, dsr_prob=0.97, pbo=0.20)
        assert r_ok.overall_verdict == "PASS"
        assert yaml.safe_load(render_candidate_yaml(r_ok))["recommended_params"] == {"x": 1}

    def test_p2_02_soxl_default_fill_config_is_realistic(self) -> None:
        _, cfg = build_soxl_instrument_and_config()
        assert cfg.fill_config == FillConfig.realistic()
        assert cfg.fill_config.market_fill_timing is MarketFillTiming.NEXT_OPEN
        assert cfg.fill_config.spread_bp == Decimal("2")
        assert cfg.fill_config.taker_slippage_bp == Decimal("3")

    def test_p2_02_scripts_unified_validation_runner_and_baseline_compare(
        self, tmp_path: Path
    ) -> None:
        bars = [
            _bar(i, "100", "102", "99", "101", symbol="SOXL/USDT:USDT", timeframe="4h")
            for i in range(10)
        ]
        base_payload, cmp_none = finalize_script_validation_run(
            {"overall_verdict": "PASS"},
            script_name="test_script",
            symbol="SOXL/USDT:USDT",
            timeframe="4h",
            bars=bars,
            fill_config=FillConfig.realistic(),
        )
        assert cmp_none is None
        assert base_payload["fingerprint"]["data_content_hash"]
        assert base_payload["fingerprint"]["cost_model_hash"]

        base_file = tmp_path / "baseline.json"
        base_file.write_text(json.dumps(base_payload), encoding="utf-8")

        # 相同数据与成本 -> comparable=True
        cand_payload, cmp_same = finalize_script_validation_run(
            {"overall_verdict": "PASS"},
            script_name="test_script",
            symbol="SOXL/USDT:USDT",
            timeframe="4h",
            bars=bars,
            fill_config=FillConfig.realistic(),
            baseline_path=base_file,
        )
        assert cmp_same is not None
        assert cmp_same.comparable is True
        assert "baseline_comparison" in cand_payload

        # 成本配置漂移 -> comparable=False
        _, cmp_drift = finalize_script_validation_run(
            {"overall_verdict": "PASS"},
            script_name="test_script",
            symbol="SOXL/USDT:USDT",
            timeframe="4h",
            bars=bars,
            fill_config=FillConfig(),
            baseline_path=base_file,
        )
        assert cmp_drift is not None
        assert cmp_drift.comparable is False

        # 验证 5 个研究脚本均已接入 validation.runner 与 --baseline-json
        script_files = [
            "scripts/run_param_validation.py",
            "scripts/run_phase0_baseline.py",
            "scripts/run_soxl_research.py",
            "scripts/run_v31_routing_experiment.py",
            "scripts/run_v32_dynamic_leverage_validation.py",
        ]
        for rel in script_files:
            content = (ROOT / rel).read_text(encoding="utf-8")
            assert "--baseline-json" in content, f"{rel} 缺少 --baseline-json"
            assert (
                "finalize_script_validation_run" in content
                or "assemble_validation_report" in content
            ), f"{rel} 未接入 exbacktest.validation.runner"
            assert (
                "compare_validation_runs" in content
                or "finalize_script_validation_run" in content
            ), f"{rel} 未接入 compare_validation_runs"
