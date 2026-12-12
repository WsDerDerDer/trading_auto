# -*- coding: utf-8 -*-
"""策略参数稳健性验证模块（exbacktest.validation）单元测试、对抗回归测试与集成测试。"""

from __future__ import annotations

from decimal import Decimal
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
import yaml

from exbacktest.engine import BacktestContext, BacktestEngine, BacktestStrategy
from exbacktest.metrics import BacktestMetrics, BacktestResult
from exbacktest.models import (
    BacktestConfig,
    Bar,
    EquityPoint,
    FillConfig,
    InstrumentConfig,
    IntraBarPath,
    MarketFillTiming,
    RoundTrip,
)
from exbacktest.validation import (
    DAY_MS,
    GatePolicy,
    ObjectiveSpec,
    ParamAxis,
    ParamGrid,
    SplitMode,
    SplitSpec,
    TimeRange,
    ValidationConfig,
    ValidationReport,
    compute_monte_carlo_drawdown,
    evaluate_grid,
    parse_grid_specs,
    rank_plateau_candidates,
    render_candidate_yaml,
    render_markdown_report,
    run_derivatives_ablation,
    run_rolling_slices,
    run_stress_checks,
    run_walk_forward,
    save_validation_artifacts,
    summarize_backtest_result,
)
from exexec.models import ZERO, MarginMode, MarketPrecision, Side


def _fake_result(
    *,
    return_pct: Any,
    max_dd_pct: Any,
    pf: Optional[Any],
    round_trips: int = 25,
    liquidations: int = 0,
    calmar: Optional[float] = None,
    initial_equity: float = 10000.0,
    rt_pnls: Optional[List[float]] = None,
    equity_curve: Optional[List[EquityPoint]] = None,
) -> BacktestResult:
    init_eq = Decimal(str(initial_equity))
    ret_dec = return_pct if isinstance(return_pct, Decimal) else Decimal(str(return_pct))
    dd_pct = max_dd_pct if isinstance(max_dd_pct, Decimal) else Decimal(str(max_dd_pct))
    pf_dec = (
        pf
        if isinstance(pf, Decimal)
        else (Decimal(str(pf)) if pf is not None else None)
    )
    if ret_dec.is_finite():
        final_eq = init_eq * (Decimal("1") + ret_dec / Decimal("100"))
        tot_ret = final_eq - init_eq
        ret_f = float(ret_dec)
    else:
        final_eq = ret_dec
        tot_ret = ret_dec
        ret_f = float("nan")

    dd_f = float(dd_pct) if dd_pct.is_finite() else float("nan")
    max_dd_val = (
        init_eq * dd_pct / Decimal("100") if dd_pct.is_finite() else dd_pct
    )

    metrics = BacktestMetrics(
        initial_equity=init_eq,
        final_equity=final_eq,
        total_return=tot_ret,
        total_return_pct=ret_dec,
        annualized_return_pct=ret_dec if ret_dec.is_finite() else None,
        max_drawdown=max_dd_val,
        max_drawdown_pct=dd_pct,
        max_drawdown_duration_bars=10,
        max_drawdown_duration_ms=36_000_000,
        sharpe_ratio=1.5 if (math.isfinite(ret_f) and ret_f > 0) else -0.5,
        sortino_ratio=2.0 if (math.isfinite(ret_f) and ret_f > 0) else -0.5,
        calmar_ratio=(
            calmar
            if calmar is not None
            else (
                ret_f / max(dd_f, 1.0)
                if (math.isfinite(ret_f) and math.isfinite(dd_f))
                else None
            )
        ),
        total_fills=round_trips * 2,
        total_round_trips=round_trips,
        win_rate=Decimal("0.6") if (math.isfinite(ret_f) and ret_f > 0) else Decimal("0.3"),
        profit_factor=pf_dec,
        avg_win=Decimal("100"),
        avg_loss=Decimal("-60"),
        expectancy=Decimal("30") if (math.isfinite(ret_f) and ret_f > 0) else Decimal("-20"),
        max_consecutive_wins=4,
        max_consecutive_losses=3,
        total_fees_quote=Decimal("50"),
        total_funding_quote=ZERO,
        total_slippage_quote=Decimal("10"),
        turnover_quote=Decimal("100000"),
        liquidation_count=liquidations,
        bars_processed=500,
        periods_per_year=17520,
    )
    rts: List[RoundTrip] = []
    if rt_pnls is not None:
        for i, p in enumerate(rt_pnls):
            p_dec = Decimal(str(p))
            rts.append(
                RoundTrip(
                    symbol="TEST/USDT:USDT",
                    side=Side.BUY,
                    entry_ts=1_000_000 + i * 3600_000,
                    exit_ts=1_000_000 + (i + 1) * 3600_000,
                    entry_price=Decimal("100"),
                    exit_price=Decimal("100") + p_dec,
                    qty=Decimal("1"),
                    gross_pnl=p_dec,
                    fees=ZERO,
                    net_pnl=p_dec,
                )
            )
    return BacktestResult(
        metrics=metrics,
        equity_curve=equity_curve or [],
        fills=[],
        round_trips=rts,
        liquidations=[],
    )


class TestParamGridAndSpec:
    def test_enforces_max_dims_and_max_combos(self) -> None:
        axes_4 = tuple(ParamAxis(f"p{i}", (1, 2)) for i in range(4))
        with pytest.raises(ValueError, match="max_dims"):
            ParamGrid(axes_4)

        g = ParamGrid(axes_4, allow_large_grid=True)
        assert g.total_candidates() == 16

        axes_big = (
            ParamAxis("a", tuple(range(15))),
            ParamAxis("b", tuple(range(10))),
        )
        with pytest.raises(ValueError, match="max_combos"):
            ParamGrid(axes_big)

    def test_blocks_derivatives_params_by_default(self) -> None:
        with pytest.raises(ValueError, match="衍生品相关参数"):
            ParamGrid((ParamAxis("enable_derivatives", (True, False)),))
        with pytest.raises(ValueError, match="衍生品相关参数"):
            ParamGrid((ParamAxis("enable_enhanced_factors", (True, False)),))

        g = ParamGrid(
            (ParamAxis("enable_derivatives", (True, False)),),
            allow_derivatives_tuning=True,
        )
        assert g.total_candidates() == 2

    def test_rejects_numeric_equivalent_duplicates_and_non_finite(self) -> None:
        """P1-8 回归：int(1) 与 Decimal('1.0') 视为重复值；NaN/Inf 被拒绝。"""
        with pytest.raises(ValueError, match="重复或数值等价"):
            ParamAxis("a", (1, Decimal("1.0")))
        with pytest.raises(ValueError, match="重复或数值等价"):
            parse_grid_specs(["foo=1,1.0"])
        with pytest.raises(ValueError, match="有限数"):
            ParamAxis("a", (float("nan"), 1.0))

    def test_parse_grid_specs_preserves_decimal_and_int(self) -> None:
        grid = parse_grid_specs(
            ["atr_sl_mult=1.8,2.0,2.2", "cooldown_bars=6,12"],
            type_hints={"atr_sl_mult": Decimal, "cooldown_bars": int},
        )
        assert grid.shape == (3, 2)
        pts = list(grid.iter_candidates())
        assert pts[0].params == {"atr_sl_mult": Decimal("1.8"), "cooldown_bars": 6}
        assert isinstance(pts[0].params["atr_sl_mult"], Decimal)
        assert isinstance(pts[0].params["cooldown_bars"], int)

    def test_split_spec_causal_folds_and_blocks_overlapping_oos(self) -> None:
        """P1-4 回归：默认禁止 step_days < oos_days；测试 ROLLING_WF 与 ANCHORED_WF。"""
        with pytest.raises(ValueError, match="重叠"):
            SplitSpec(mode=SplitMode.ROLLING_WF, is_days=60, oos_days=30, step_days=15)

        t0 = 1_700_000_000_000
        t_end = t0 + 190 * DAY_MS
        bar_ms = 1_800_000  # 30m
        for mode in (SplitMode.ROLLING_WF, SplitMode.ANCHORED_WF):
            spec = SplitSpec(
                mode=mode,
                is_days=60,
                oos_days=30,
                step_days=30,
                warmup_days=30,
                purge_bars=4,
            )
            folds = spec.generate_folds(t0, t_end, bar_ms)
            assert len(folds) >= 3
            for i, f in enumerate(folds):
                assert f.is_window.warmup_start_ts >= t0
                assert f.is_window.eval_start_ts >= f.is_window.warmup_start_ts
                assert f.oos_window.eval_start_ts == f.is_window.eval_end_ts + 4 * bar_ms
                assert f.oos_window.eval_end_ts <= t_end
                if mode is SplitMode.ANCHORED_WF:
                    assert f.is_window.eval_start_ts == t0 + 30 * DAY_MS
                if i > 0:
                    assert f.oos_window.eval_start_ts >= folds[i - 1].oos_window.eval_end_ts


class TestObjectiveAndGateAdversarial:
    def test_nan_inf_fail_closed_no_crash_and_no_positive_score(self) -> None:
        """P0-3 回归：NaN/Inf 在门禁中 Fail-Closed 不抛异常，在打分中不得正分。"""
        gate = GatePolicy(min_round_trips=10, max_drawdown_pct=Decimal("50"))
        obj = ObjectiveSpec()

        for bad_res in (
            _fake_result(return_pct=Decimal("NaN"), max_dd_pct=10.0, pf=2.0),
            _fake_result(return_pct=Decimal("Infinity"), max_dd_pct=10.0, pf=2.0),
            _fake_result(return_pct=50.0, max_dd_pct=Decimal("NaN"), pf=2.0),
            _fake_result(return_pct=50.0, max_dd_pct=10.0, pf=Decimal("NaN")),
        ):
            ok_std, reasons_std = gate.check_standard(bad_res.metrics)
            ok_str, reasons_str = gate.check_stress(bad_res.metrics)
            assert not ok_std and any("non_finite" in r for r in reasons_std)
            assert not ok_str and any("non_finite" in r for r in reasons_str)
            assert obj.score(bad_res.metrics) <= 0.0

    def test_negative_return_cannot_score_positive_and_high_return_no_saturation(self) -> None:
        """P1-2 回归：负收益不得正分；高收益区间仍有区分度不饱和。"""
        obj = ObjectiveSpec()
        neg_res = _fake_result(return_pct=-5.0, max_dd_pct=10.0, pf=2.0, calmar=-0.5)
        assert obj.score(neg_res.metrics) <= 0.0

        high_a = _fake_result(return_pct=800.0, max_dd_pct=35.0, pf=2.1)
        high_b = _fake_result(return_pct=1150.0, max_dd_pct=30.0, pf=2.1)
        assert obj.score(high_b.metrics) > obj.score(high_a.metrics)

    def test_fail_closed_gates_standard_and_stress(self) -> None:
        gate = GatePolicy(
            require_zero_liquidations=True,
            min_round_trips=15,
            max_drawdown_pct=Decimal("40"),
            min_profit_factor=Decimal("1.10"),
        )
        ok, reasons = gate.check_standard(
            _fake_result(return_pct=90.0, max_dd_pct=20.0, pf=2.5, liquidations=1).metrics
        )
        assert not ok and any("liquidation_count" in r for r in reasons)

        ok, reasons = gate.check_standard(
            _fake_result(return_pct=50.0, max_dd_pct=10.0, pf=3.0, round_trips=5).metrics
        )
        assert not ok and any("round_trips" in r for r in reasons)

        ok, reasons = gate.check_stress(
            _fake_result(return_pct=-5.0, max_dd_pct=25.0, pf=0.85, round_trips=20).metrics
        )
        assert not ok and any("stress_return" in r for r in reasons)


class TestPlateauDetection:
    def test_rejects_isolated_spike_and_selects_smooth_plateau(self) -> None:
        grid = ParamGrid(
            (
                ParamAxis("a", (0, 1, 2, 3, 4)),
                ParamAxis("b", (0, 1, 2, 3, 4)),
            )
        )
        plateau_coords = {(3, 3), (2, 3), (4, 3), (3, 2), (3, 4)}

        def fake_eval(params: Dict[str, Any], win: TimeRange, stress: bool) -> BacktestResult:
            c = (params["a"], params["b"])
            if c == (0, 0):
                return _fake_result(return_pct=280.0, max_dd_pct=15.0, pf=3.9)
            if c in {(0, 1), (1, 0)}:
                return _fake_result(return_pct=1.0, max_dd_pct=45.0, pf=1.06)
            if c in plateau_coords:
                return _fake_result(return_pct=85.0, max_dd_pct=18.0, pf=2.1)
            return _fake_result(return_pct=-15.0, max_dd_pct=35.0, pf=0.7)

        win = TimeRange("FULL", 100_000, 200_000, 50_000)
        gate = GatePolicy(min_round_trips=10, max_drawdown_pct=Decimal("50"))
        evals = evaluate_grid(
            grid=grid, window=win, evaluator=fake_eval, gate=gate, objective=ObjectiveSpec()
        )
        ranked = rank_plateau_candidates(
            evals, grid, std_penalty=0.50, max_neighbor_fail_ratio=0.40, top_k=5
        )
        assert len(ranked) >= 1
        assert ranked[0].coords == (3, 3)

    def test_local_trough_cannot_beat_flat_plateau(self) -> None:
        """P0-4 回归：低谷点（自身弱、邻居强）不得借邻居高分反超自身或击败平坦高原。"""
        grid = ParamGrid((ParamAxis("a", (0, 1, 2)), ParamAxis("b", (0, 1, 2))))
        # (0,1) 是局部低谷（收益仅 5%），其邻居 (0,0), (0,2), (1,1) 很高
        # 但 (1,1) 自身及周围整体更强
        def fake_eval(params: Dict[str, Any], win: TimeRange, stress: bool) -> BacktestResult:
            c = (params["a"], params["b"])
            if c == (0, 1):
                return _fake_result(return_pct=5.0, max_dd_pct=30.0, pf=1.08)
            return _fake_result(return_pct=120.0, max_dd_pct=15.0, pf=2.4)

        win = TimeRange("FULL", 100_000, 200_000, 50_000)
        gate = GatePolicy(min_round_trips=10, max_drawdown_pct=Decimal("50"))
        evals = evaluate_grid(
            grid=grid, window=win, evaluator=fake_eval, gate=gate, objective=ObjectiveSpec()
        )
        ranked = rank_plateau_candidates(evals, grid, top_k=0)
        trough = next(c for c in ranked if c.coords == (0, 1))
        assert trough.plateau_score <= trough.center_eval.raw_score
        assert ranked[0].coords != (0, 1)

    def test_cliff_edge_rejected_and_single_point_grid_supported(self) -> None:
        grid = ParamGrid((ParamAxis("a", (0, 1, 2)), ParamAxis("b", (0, 1, 2))))

        def fake_eval(params: Dict[str, Any], win: TimeRange, stress: bool) -> BacktestResult:
            if (params["a"], params["b"]) == (1, 1):
                return _fake_result(return_pct=120.0, max_dd_pct=12.0, pf=2.5)
            return _fake_result(return_pct=-20.0, max_dd_pct=65.0, pf=0.5, liquidations=1)

        win = TimeRange("FULL", 100_000, 200_000, 50_000)
        gate = GatePolicy(min_round_trips=10, max_drawdown_pct=Decimal("50"))
        evals = evaluate_grid(
            grid=grid, window=win, evaluator=fake_eval, gate=gate, objective=ObjectiveSpec()
        )
        assert rank_plateau_candidates(evals, grid, max_neighbor_fail_ratio=0.40) == []

        # 单点 1x1 网格退化支持
        g1 = ParamGrid((ParamAxis("a", (1,)),))
        e1 = evaluate_grid(
            grid=g1,
            window=win,
            evaluator=lambda p, w, s: _fake_result(return_pct=40.0, max_dd_pct=10.0, pf=1.8),
            gate=gate,
            objective=ObjectiveSpec(),
        )
        r1 = rank_plateau_candidates(e1, g1)
        assert len(r1) == 1 and r1[0].coords == (0,)


class TestWalkForwardAndMonteCarlo:
    def test_compounding_monte_carlo_does_not_overestimate_drawdown(self) -> None:
        """P0-1 回归：复利策略净值翻倍后的正常 -10% 止损不得造成 MC P95 虚高至 70%~100%。"""
        # 模拟 40 笔复利交易：每笔按当前权益 +12% / -8% 交替（总净值翻倍以上）
        eq = 10000.0
        pnls: List[float] = []
        for i in range(40):
            r = 0.12 if (i % 3 != 0) else -0.08
            pnl = eq * r
            pnls.append(pnl)
            eq += pnl

        res = _fake_result(
            return_pct=(eq / 10000.0 - 1.0) * 100.0,
            max_dd_pct=15.0,
            pf=2.2,
            round_trips=40,
            initial_equity=10000.0,
            rt_pnls=pnls,
        )
        summary = summarize_backtest_result(
            coords=(0,),
            params={"a": 1},
            window_name="F1_OOS",
            mode="standard",
            result=res,
            gate=GatePolicy(min_round_trips=10),
            objective=ObjectiveSpec(),
            elapsed_sec=0.01,
        )
        # 验证逐笔百分比收益率严格落回 [-0.08, +0.12]
        assert min(summary.round_trip_returns) == pytest.approx(-0.08, abs=1e-6)
        assert max(summary.round_trip_returns) == pytest.approx(0.12, abs=1e-6)

        mc = compute_monte_carlo_drawdown(
            summary.round_trip_returns, iterations=500, seed=42, compounding=True
        )
        assert mc is not None
        assert mc.p95_max_dd_pct < 45.0
        assert mc.p99_max_dd_pct < 60.0

    def test_walk_forward_strict_causality_and_oos_dd_breach_warns(self) -> None:
        t0 = 1_700_000_000_000
        t_end = t0 + 190 * DAY_MS
        bar_ms = 3_600_000
        split = SplitSpec(
            mode=SplitMode.ROLLING_WF,
            is_days=60,
            oos_days=30,
            step_days=30,
            warmup_days=30,
            purge_bars=4,
        )
        folds = split.generate_folds(t0, t_end, bar_ms)
        grid = ParamGrid((ParamAxis("x", (1, 2, 3)),))
        seen_windows: List[Tuple[str, int, int, bool]] = []

        def causal_eval(params: Dict[str, Any], win: TimeRange, stress: bool) -> BacktestResult:
            seen_windows.append((win.name, win.eval_start_ts, win.eval_end_ts, stress))
            assert win.warmup_start_ts <= win.eval_start_ts < win.eval_end_ts <= t_end
            base = 25.0 if params["x"] == 2 else 18.0
            ret = base * (0.7 if stress else 1.0)
            pnls = [400.0, -150.0, 350.0, -100.0, 300.0] * 3
            return _fake_result(
                return_pct=ret,
                max_dd_pct=12.0,
                pf=1.9 if not stress else 1.5,
                round_trips=15,
                rt_pnls=pnls,
            )

        wf = run_walk_forward(
            grid=grid,
            folds=folds,
            evaluator=causal_eval,
            gate=GatePolicy(
                min_round_trips=10,
                max_drawdown_pct=Decimal("40"),
                min_dsr=None,
                max_pbo=None,
            ),
            objective=ObjectiveSpec(),
            is_min_round_trips=10,
            oos_min_round_trips=5,
            mc_iterations=200,
            mc_seed=123,
        )
        assert wf.verdict == "PASS"
        assert wf.valid_fold_count == len(folds)
        for f in folds:
            is_calls = [w for w in seen_windows if w[0] == f.is_window.name]
            oos_calls = [w for w in seen_windows if w[0] == f.oos_window.name]
            assert len(is_calls) == grid.total_candidates()
            assert len(oos_calls) == 2
            for _, _, is_end, _ in is_calls:
                for _, oos_start, _, _ in oos_calls:
                    assert is_end + f.purge_ms <= oos_start

        # P1-5 回归：OOS 单折回撤超门禁时不得给出 PASS
        def oos_high_dd_eval(params: Dict[str, Any], win: TimeRange, stress: bool) -> BacktestResult:
            is_oos = win.name.endswith("_OOS")
            return _fake_result(
                return_pct=20.0,
                max_dd_pct=65.0 if is_oos else 15.0,
                pf=1.6,
                round_trips=15,
                rt_pnls=[200.0, -100.0] * 7,
            )

        wf_breach = run_walk_forward(
            grid=grid,
            folds=folds,
            evaluator=oos_high_dd_eval,
            gate=GatePolicy(
                min_round_trips=10,
                max_drawdown_pct=Decimal("40"),
                min_dsr=None,
                max_pbo=None,
            ),
            objective=ObjectiveSpec(),
            is_min_round_trips=10,
            mc_iterations=100,
        )
        assert wf_breach.verdict == "WARN"
        assert any("回撤超门禁" in r for r in wf_breach.verdict_reasons)


class TestReportAndFailClosedYaml:
    def test_fail_verdict_never_outputs_recommended_params_in_yaml(self) -> None:
        """P0-2 回归：压力测试失败或整体 FAIL 时，YAML 草案中 recommended_params 必为 null。"""
        grid = ParamGrid((ParamAxis("x", (1,)),))
        win = TimeRange("FULL", 100_000, 200_000, 50_000)
        gate = GatePolicy(min_round_trips=10, require_stress_pass=True)
        obj = ObjectiveSpec()
        std_ev = summarize_backtest_result(
            coords=(0,),
            params={"x": 1},
            window_name="FULL",
            mode="standard",
            result=_fake_result(return_pct=40.0, max_dd_pct=15.0, pf=1.8),
            gate=gate,
            objective=obj,
            elapsed_sec=0.01,
        )
        stress_checks = run_stress_checks(
            candidates=[std_ev],
            window=win,
            evaluator=lambda p, w, s: _fake_result(
                return_pct=-15.0, max_dd_pct=60.0, pf=0.6, liquidations=1
            ),
            gate=gate,
            objective=obj,
        )
        assert not stress_checks[0].passed_stress_gate
        report = ValidationReport(
            strategy_name="TestStrat",
            symbol="TEST/USDT:USDT",
            exec_timeframe="30m",
            full_window=win,
            config=ValidationConfig(grid=grid, gate=gate, objective=obj),
            grid_evals=(std_ev,),
            plateau_candidates=(),
            stress_checks=tuple(stress_checks),
            ablation=None,
            walk_forward=None,
            rolling_slices=(),
            recommended_candidate=stress_checks[0],  # 即使调用方误传，render_candidate_yaml 也必须兜底拦截
            overall_verdict="FAIL",
            verdict_reasons=("stress_failed",),
        )
        parsed = yaml.safe_load(render_candidate_yaml(report))
        assert parsed["overall_verdict"] == "FAIL"
        assert parsed["recommended_params"] is None

    def test_4d_grid_rendering_and_sequential_section_numbers(self, tmp_path: Path) -> None:
        """P1-6 & P1-9 回归：4D 网格完整渲染全部 16 个点，且 Markdown 章节编号连续无跳号。"""
        grid = ParamGrid(
            (
                ParamAxis("a", (1, 2)),
                ParamAxis("b", (10, 20)),
                ParamAxis("c", (100, 200)),
                ParamAxis("d", (0.1, 0.2)),
            ),
            allow_large_grid=True,
        )
        win = TimeRange("FULL", 100_000, 200_000, 50_000)
        gate = GatePolicy(min_round_trips=10)
        obj = ObjectiveSpec()
        evals = evaluate_grid(
            grid=grid,
            window=win,
            evaluator=lambda p, w, s: _fake_result(
                return_pct=20.0 + p["a"] + p["b"] * 0.1 + p["d"] * 10,
                max_dd_pct=10.0,
                pf=1.6,
            ),
            gate=gate,
            objective=obj,
        )
        report = ValidationReport(
            strategy_name="Test4D",
            symbol="TEST/USDT:USDT",
            exec_timeframe="30m",
            full_window=win,
            config=ValidationConfig(grid=grid, gate=gate, objective=obj),
            grid_evals=tuple(evals),
            plateau_candidates=tuple(rank_plateau_candidates(evals, grid, top_k=0)),
            stress_checks=(),
            ablation=None,
            walk_forward=None,
            rolling_slices=(),
            recommended_candidate=None,
            overall_verdict="FAIL",
            verdict_reasons=("no_stress_run",),
        )
        md = render_markdown_report(report)
        # 4 个 (a, b) 切片全部出现
        assert "#### 切片 `a = 1` , `b = 10`" in md
        assert "#### 切片 `a = 2` , `b = 20`" in md
        # 无消融/WF/切片时，章节编号必须是 1 -> 2 -> 3（绝不跳到 6）
        h2_lines = [ln for ln in md.splitlines() if ln.startswith("## ")]
        assert [ln.split(".")[0] for ln in h2_lines] == ["## 1", "## 2", "## 3"]

        paths = save_validation_artifacts(report, tmp_path, "test4d")
        assert json.loads(paths["json"].read_text(encoding="utf-8"))["meta"]["strategy_name"] == "Test4D"


class _SimpleSmaStrategy(BacktestStrategy):
    """用于端到端 BacktestEngine 集成测试的极简因果均线策略。"""

    def __init__(self, symbol: str, fast: int, slow: int, eval_start_ts: int) -> None:
        self.symbol = symbol
        self.fast = int(fast)
        self.slow = int(slow)
        self.eval_start_ts = eval_start_ts
        self._closes: List[Decimal] = []

    def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
        if bar.symbol != self.symbol:
            return
        self._closes.append(bar.close)
        if bar.ts < self.eval_start_ts or len(self._closes) < self.slow:
            return
        fast_ma = sum(self._closes[-self.fast :]) / Decimal(self.fast)
        slow_ma = sum(self._closes[-self.slow :]) / Decimal(self.slow)
        pos = ctx.position(self.symbol)
        qty = Decimal("1")
        if fast_ma > slow_ma and pos.contracts <= ZERO:
            ctx.buy_market(self.symbol, qty if pos.contracts == ZERO else abs(pos.contracts) + qty)
        elif fast_ma < slow_ma and pos.contracts > ZERO:
            ctx.sell_market(self.symbol, pos.contracts, reduce_only=True)


def test_end_to_end_with_real_backtest_engine_and_report(tmp_path: Path) -> None:
    """端到端验证：真实 BacktestEngine -> 网格 -> 高原 -> 压力测试 -> 报告落盘。"""
    sym = "SYN/USDT:USDT"
    bar_ms = 3_600_000
    t0 = 1_700_000_000_000
    bars: List[Bar] = []
    for i in range(600):
        px = 100.0 + 0.08 * i + 8.0 * math.sin(i / 8.0)
        o = Decimal(f"{px:.2f}")
        h = Decimal(f"{px + 1.2:.2f}")
        l = Decimal(f"{max(1.0, px - 1.2):.2f}")
        c = Decimal(f"{px + 0.3 * math.cos(i / 4.0):.2f}")
        bars.append(
            Bar(
                symbol=sym,
                ts=t0 + i * bar_ms,
                open=o,
                high=max(o, h, c),
                low=min(o, l, c),
                close=c,
                volume=Decimal("1000"),
                closed=True,
            )
        )

    inst = InstrumentConfig(
        symbol=sym,
        exchange="binance",
        market_type="futures",
        precision=MarketPrecision(
            price_tick=Decimal("0.01"),
            amount_step=Decimal("0.01"),
            min_amount=Decimal("0.01"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
        ),
        leverage=Decimal("2"),
        max_leverage=Decimal("5"),
        margin_mode=MarginMode.CROSS,
    )

    def real_eval(params: Dict[str, Any], win: TimeRange, stress: bool) -> BacktestResult:
        win_bars = [
            b
            for b in bars
            if win.warmup_start_ts <= b.ts and b.ts + bar_ms <= win.eval_end_ts
        ]
        fill_cfg = (
            FillConfig(
                intra_bar_path=IntraBarPath.PESSIMISTIC,
                market_fill_timing=MarketFillTiming.NEXT_OPEN,
                spread_bp=Decimal("2"),
                taker_slippage_bp=Decimal("3"),
            )
            if stress
            else FillConfig()
        )
        cfg = BacktestConfig(initial_cash=Decimal("10000"), fill_config=fill_cfg)
        eng = BacktestEngine({sym: inst}, cfg)
        strat = _SimpleSmaStrategy(
            sym, fast=params["fast"], slow=params["slow"], eval_start_ts=win.eval_start_ts
        )
        return eng.run(strat, {sym: win_bars})

    grid = ParamGrid((ParamAxis("fast", (3, 5, 7)), ParamAxis("slow", (14, 18, 22))))
    full_win = TimeRange(
        name="FULL",
        eval_start_ts=t0 + 40 * bar_ms,
        eval_end_ts=t0 + 600 * bar_ms,
        warmup_start_ts=t0,
    )
    gate = GatePolicy(
        min_round_trips=3,
        max_drawdown_pct=Decimal("40"),
        min_profit_factor=Decimal("0.5"),
        min_return_pct=None,
        min_stress_return_pct=Decimal("-50"),
        min_stress_profit_factor=Decimal("0.1"),
    )
    obj = ObjectiveSpec()
    evals = evaluate_grid(
        grid=grid, window=full_win, evaluator=real_eval, gate=gate, objective=obj
    )
    assert len(evals) == 9
    plateaus = rank_plateau_candidates(evals, grid, top_k=3, include_rejected=True)
    accepted = [p for p in plateaus if p.accepted][:3]
    stress_res = run_stress_checks(
        candidates=[p.center_eval for p in accepted],
        window=full_win,
        evaluator=real_eval,
        gate=gate,
        objective=obj,
    )
    assert len(stress_res) == len(accepted)

    report = ValidationReport(
        strategy_name="SimpleSma",
        symbol=sym,
        exec_timeframe="1h",
        full_window=full_win,
        config=ValidationConfig(grid=grid, gate=gate, objective=obj),
        grid_evals=tuple(evals),
        plateau_candidates=tuple(plateaus),
        stress_checks=tuple(stress_res),
        ablation=None,
        walk_forward=None,
        rolling_slices=(),
        recommended_candidate=stress_res[0] if stress_res else None,
        overall_verdict="PASS" if stress_res else "FAIL",
        verdict_reasons=("end_to_end_ok",),
    )
    paths = save_validation_artifacts(report, tmp_path, "sma_val")
    assert paths["json"].exists()
    assert paths["markdown"].exists()
    assert paths["yaml"].exists()
    parsed_yaml = yaml.safe_load(paths["yaml"].read_text(encoding="utf-8"))
    assert parsed_yaml["status"] == "DRAFT_REQUIRES_MANUAL_REVIEW"


def test_r1_single_candidate_stress_and_slices_always_dispatch_to_executor() -> None:
    """R1 回归：当传入 executor 且仅 1 个候选进入压力测试/切片时，必须走 executor 而非回退主进程。"""

    class _FakePool:
        def __init__(self) -> None:
            self.map_calls = 0

        def map(self, fn: Any, iterable: Any) -> Any:
            self.map_calls += 1
            return [fn(item) for item in iterable]

    win = TimeRange("FULL", 100_000, 200_000, 50_000)
    gate = GatePolicy(min_round_trips=10)
    obj = ObjectiveSpec()
    std_ev = summarize_backtest_result(
        coords=(0,),
        params={"x": 1},
        window_name="FULL",
        mode="standard",
        result=_fake_result(return_pct=30.0, max_dd_pct=10.0, pf=1.8),
        gate=gate,
        objective=obj,
        elapsed_sec=0.01,
    )
    pool = _FakePool()
    res = run_stress_checks(
        candidates=[std_ev],
        window=win,
        evaluator=lambda p, w, s: _fake_result(return_pct=20.0, max_dd_pct=12.0, pf=1.5),
        gate=gate,
        objective=obj,
        executor=pool,  # type: ignore[arg-type]
    )
    assert len(res) == 1
    assert pool.map_calls == 1

    slices = run_rolling_slices(
        params={"x": 1},
        coords=(0,),
        slices=[win],
        evaluator=lambda p, w, s: _fake_result(return_pct=20.0, max_dd_pct=12.0, pf=1.5),
        gate=gate,
        objective=obj,
        executor=pool,  # type: ignore[arg-type]
    )
    assert len(slices) == 1
    assert pool.map_calls == 2
