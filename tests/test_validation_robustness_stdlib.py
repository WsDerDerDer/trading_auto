# -*- coding: utf-8 -*-
"""Wave 2 Module 5 定向验收测试：纯标准库 Circular Block Bootstrap、非年化 DSR 与 CSCV PBO。"""

from __future__ import annotations

import ast
from decimal import Decimal
import inspect
import json
import math
from pathlib import Path
import random
import sys
from typing import List

import pytest
import yaml

from exbacktest.metrics import BacktestMetrics, BacktestResult
from exbacktest.models import EquityPoint
from exbacktest.validation import (
    DSRResult,
    GatePolicy,
    MonteCarloSummary,
    ObjectiveSpec,
    ParamAxis,
    ParamGrid,
    PBOResult,
    TimeRange,
    ValidationConfig,
    ValidationReport,
    build_cscv_score_matrix,
    compute_deflated_sharpe_ratio,
    compute_monte_carlo_drawdown,
    compute_pbo_cscv,
    extract_bar_returns,
    render_candidate_yaml,
    render_markdown_report,
    save_validation_artifacts,
    summarize_backtest_result,
)
from exbacktest.validation.robustness import _norm_cdf, _norm_ppf
from exexec.models import ZERO


class TestStdlibOnlyAndMathPrimitives:
    def test_robustness_module_uses_stdlib_only_no_numpy_or_scipy(self) -> None:
        """硬断言：robustness.py 严格仅使用 Python 标准库，零 numpy/scipy 导入。"""
        src_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "exbacktest"
            / "validation"
            / "robustness.py"
        )
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        imported_roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])

        assert "numpy" not in imported_roots
        assert "scipy" not in imported_roots
        stdlib_names = getattr(sys, "stdlib_module_names", set())
        if stdlib_names:
            non_stdlib = imported_roots - stdlib_names - {"__future__"}
            assert non_stdlib == set(), f"发现非标准库导入: {non_stdlib}"

    def test_acklam_norm_ppf_and_erf_norm_cdf_roundtrip_accuracy(self) -> None:
        """验证 Acklam 逆正态与 erf 正态 CDF 在中心与尾部均达到高精往返一致。"""
        test_probs = [1e-6, 1e-4, 0.01, 0.02424, 0.02426, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975, 0.9999, 1.0 - 1e-6]
        for p in test_probs:
            z = _norm_ppf(p)
            p_back = _norm_cdf(z)
            assert p_back == pytest.approx(p, abs=1e-8)

        assert _norm_ppf(0.5) == pytest.approx(0.0, abs=1e-12)
        assert _norm_ppf(0.975) == pytest.approx(1.9599639845, abs=1e-7)

        for bad_p in (0.0, 1.0, -0.1, 1.1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                _norm_ppf(bad_p)


class TestCircularBlockBootstrap:
    def test_negative_block_size_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="block_size"):
            compute_monte_carlo_drawdown([0.02, -0.01, 0.03], block_size=-1)
        with pytest.raises(ValueError, match="block_size"):
            compute_monte_carlo_drawdown([], block_size=-2)

    def test_block_size_one_matches_default_iid_behavior(self) -> None:
        rets = [0.05, -0.03, 0.04, -0.06, 0.02, 0.01, -0.02, 0.03] * 4
        mc_default = compute_monte_carlo_drawdown(rets, iterations=300, seed=77)
        mc_b1 = compute_monte_carlo_drawdown(rets, iterations=300, seed=77, block_size=1)
        assert mc_default is not None and mc_b1 is not None
        assert mc_default == mc_b1
        assert mc_b1.block_size == 1
        assert mc_b1.to_dict()["block_size"] == 1

    def test_block_size_zero_auto_cube_root_and_upper_clamp(self) -> None:
        rets_27 = [0.02, -0.01, 0.01] * 9  # n = 27 -> round(27**(1/3)) = 3
        mc_auto = compute_monte_carlo_drawdown(rets_27, iterations=100, seed=42, block_size=0)
        assert mc_auto is not None
        assert mc_auto.block_size == 3

        rets_5 = [0.02, -0.01, 0.03, -0.02, 0.01]
        mc_clamped = compute_monte_carlo_drawdown(rets_5, iterations=100, seed=42, block_size=50)
        assert mc_clamped is not None
        assert mc_clamped.block_size == 5

    def test_block_size_five_preserves_loss_clustering_and_geometric_clamp(self) -> None:
        """block_size=5 保留连亏聚集效应（回撤分布显著高于打散连亏的 i.i.d.），且净值恒 >= 0。"""
        # 构造强自相关连亏/连盈序列：每 5 笔连续 -8% 后接 5 笔连续 +9.5%
        clustered: List[float] = ([-0.08] * 5 + [0.095] * 5) * 6
        mc_iid = compute_monte_carlo_drawdown(
            clustered, iterations=600, seed=42, compounding=True, block_size=1
        )
        mc_blk = compute_monte_carlo_drawdown(
            clustered, iterations=600, seed=42, compounding=True, block_size=5
        )
        assert mc_iid is not None and mc_blk is not None
        assert mc_blk.block_size == 5
        assert mc_blk.p50_max_dd_pct > mc_iid.p50_max_dd_pct
        assert mc_blk.p95_max_dd_pct > mc_iid.p95_max_dd_pct

        # 极端爆仓收益 r < -1.0 时几何复利钳位确保净值 >= 0 且回撤不超过 100%
        extreme = [0.10, -1.50, 0.20, -1.20, 0.05] * 4
        mc_ext = compute_monte_carlo_drawdown(
            extreme, iterations=200, seed=7, compounding=True, block_size=5
        )
        assert mc_ext is not None
        assert 0.0 <= mc_ext.p50_max_dd_pct <= 100.0
        assert 0.0 <= mc_ext.p95_max_dd_pct <= 100.0
        assert 0.0 <= mc_ext.p99_max_dd_pct <= 100.0


class TestDeflatedSharpeRatio:
    def test_signature_forbids_external_annualized_sharpe_ratio(self) -> None:
        sig = inspect.signature(compute_deflated_sharpe_ratio)
        assert "sharpe_ratio" not in sig.parameters
        assert "period_returns" in sig.parameters

    def test_edge_cases_short_sample_and_zero_variance(self) -> None:
        assert compute_deflated_sharpe_ratio([0.01] * 9) is None
        assert compute_deflated_sharpe_ratio([0.01] * 20) is None
        # 过滤非有限值后不足 10 条返回 None
        assert compute_deflated_sharpe_ratio([0.01, -0.005] * 4 + [float("nan"), float("inf")]) is None

    def test_non_annualized_sharpe_and_monotonic_decay_with_n_trials(self) -> None:
        """非年化 SR 无 sqrt(365) 放大；n_trials 增大时 SR* 严格上升、dsr_prob 严格单调下降。"""
        rng = random.Random(2026)
        rets = [0.002 + rng.gauss(0.0, 0.015) for _ in range(250)]

        mean_r = sum(rets) / len(rets)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1))
        expected_raw_sr = mean_r / std_r

        res_1 = compute_deflated_sharpe_ratio(rets, n_trials=1)
        assert isinstance(res_1, DSRResult)
        assert res_1.raw_sharpe == pytest.approx(expected_raw_sr, rel=1e-9)
        assert abs(res_1.raw_sharpe) < 1.0  # 绝无 sqrt(365) 年化放大
        assert res_1.expected_max_sharpe == 0.0
        assert res_1.n_trials == 1

        # n_trials <= 0 钳位为 1
        res_0 = compute_deflated_sharpe_ratio(rets, n_trials=0)
        assert res_0 == res_1

        prev_sr_star = res_1.expected_max_sharpe
        prev_prob = res_1.dsr_prob
        for n_trials in (2, 5, 20, 100, 500):
            res = compute_deflated_sharpe_ratio(rets, n_trials=n_trials)
            assert res is not None
            assert res.expected_max_sharpe > prev_sr_star
            assert res.dsr_prob < prev_prob
            prev_sr_star = res.expected_max_sharpe
            prev_prob = res.dsr_prob

    def test_trial_sr_variance_validation_and_se_numerator_clamp(self) -> None:
        rng = random.Random(99)
        rets = [0.003 + rng.gauss(0.0, 0.01) for _ in range(120)]

        res_default = compute_deflated_sharpe_ratio(rets, n_trials=50)
        res_zero = compute_deflated_sharpe_ratio(rets, n_trials=50, trial_sr_variance=0.0)
        res_neg = compute_deflated_sharpe_ratio(rets, n_trials=50, trial_sr_variance=-0.5)
        res_nan = compute_deflated_sharpe_ratio(rets, n_trials=50, trial_sr_variance=float("nan"))
        res_inf = compute_deflated_sharpe_ratio(rets, n_trials=50, trial_sr_variance=float("inf"))
        assert res_default is not None
        assert res_zero == res_default
        assert res_neg == res_default
        assert res_nan == res_default
        assert res_inf == res_default
        assert res_default.trial_sr_std == pytest.approx(1.0 / math.sqrt(len(rets) - 1), rel=1e-12)

        res_custom = compute_deflated_sharpe_ratio(rets, n_trials=50, trial_sr_variance=0.04)
        assert res_custom is not None
        assert res_custom.trial_sr_std == pytest.approx(0.2, rel=1e-12)

        # 极端右偏高夏普序列不应因分子 <= 0 抛 math domain error
        skewed = [0.001] * 18 + [0.50, 0.60]
        res_skew = compute_deflated_sharpe_ratio(skewed, n_trials=10)
        assert res_skew is not None
        assert math.isfinite(res_skew.sharpe_std_error)
        assert 0.0 <= res_skew.dsr_prob <= 1.0


class TestCSCVPBO:
    def test_build_score_matrix_validation_and_zero_variance_slice(self) -> None:
        # 不等长返回空矩阵
        assert build_cscv_score_matrix([[0.01] * 16, [0.01] * 15], n_slices=4) == []
        # 候选数 < 2 或切片数为奇数 / < 4 返回空矩阵
        assert build_cscv_score_matrix([[0.01] * 16], n_slices=4) == []
        assert build_cscv_score_matrix([[0.01] * 16, [0.02] * 16], n_slices=3) == []
        assert build_cscv_score_matrix([[0.01] * 16, [0.02] * 16], n_slices=2) == []

        # 最小切片长度校验：sharpe 需 >= 2，mean_return 需 >= 1
        assert build_cscv_score_matrix([[0.01] * 7, [0.02] * 7], n_slices=4, metric="sharpe") == []
        mat_mean = build_cscv_score_matrix([[0.01] * 4, [0.02] * 4], n_slices=4, metric="mean_return")
        assert len(mat_mean) == 2 and len(mat_mean[0]) == 4

        # 单切片零方差 Sharpe 记为 0.0（防除零），且头部 M % S 根 bar 正确丢弃
        # M=10, S=4 -> 丢弃前 2 根，每切片 2 根
        c0 = [999.0, 999.0, 0.05, 0.05, 0.01, 0.03, -0.02, -0.02, 0.02, 0.04]
        c1 = [999.0, 999.0, -0.01, 0.01, 0.00, 0.00, 0.01, 0.03, -0.01, -0.01]
        mat = build_cscv_score_matrix([c0, c1], n_slices=4, metric="sharpe")
        assert len(mat) == 2 and len(mat[0]) == 4
        assert mat[0][0] == 0.0  # [0.05, 0.05] 零方差 -> 0.0
        assert mat[0][2] == 0.0  # [-0.02, -0.02] 零方差 -> 0.0
        assert mat[1][1] == 0.0  # [0.00, 0.00] 零方差 -> 0.0

        with pytest.raises(ValueError, match="metric"):
            build_cscv_score_matrix([[0.01] * 8, [0.02] * 8], n_slices=4, metric="invalid")  # type: ignore[arg-type]

    def test_pbo_all_equal_oos_scores_has_zero_median_logit(self) -> None:
        """全相等 OOS 得分采用 1-indexed midrank，ω_c=0.5 且 median_logit=0.0 无方向偏移。"""
        equal_mat = [[0.0] * 8 for _ in range(5)]
        res = compute_pbo_cscv(equal_mat)
        assert res is not None
        assert res.median_logit == pytest.approx(0.0, abs=1e-12)
        assert res.pbo == pytest.approx(1.0, abs=1e-12)

    def test_pbo_pure_noise_overfit_and_stable_edge_regimes(self) -> None:
        """核心验收：纯噪声 PBO≈0.5，强过拟合 PBO>0.7，稳定正期望 PBO<0.2。"""
        # 1. 纯噪声构造（跨 20 次独立纯噪声实现取期望，消除单样本全段均值漂移方差）
        noise_pbos: List[float] = []
        for trial_seed in range(20):
            rng_noise = random.Random(1000 + trial_seed)
            noise_bars = [
                [rng_noise.gauss(0.0, 0.01) for _ in range(160)]
                for _ in range(10)
            ]
            noise_mat = build_cscv_score_matrix(noise_bars, n_slices=16, metric="sharpe")
            noise_res = compute_pbo_cscv(noise_mat, max_combinations=200, seed=42)
            assert isinstance(noise_res, PBOResult)
            noise_pbos.append(noise_res.pbo)
        mean_noise_pbo = sum(noise_pbos) / len(noise_pbos)
        assert 0.40 <= mean_noise_pbo <= 0.60

        # 2. 强过拟合构造：每个候选仅在极少数特定切片暴涨、其余切片为负（IS 选出特化冠军，OOS 必扑街）
        overfit_mat: List[List[float]] = []
        for s_idx in range(16):
            row = [-0.5] * 16
            row[s_idx] = 5.0
            overfit_mat.append(row)
        overfit_pbo = compute_pbo_cscv(overfit_mat, max_combinations=1000, seed=42)
        assert overfit_pbo is not None
        assert overfit_pbo.pbo > 0.70
        assert overfit_pbo.high_overfit_risk is True

        # 3. 稳定正期望构造：候选 0 在全部切片稳定领先且为正
        rng_edge = random.Random(77)
        stable_mat: List[List[float]] = []
        stable_mat.append([1.2 + rng_edge.gauss(0.0, 0.05) for _ in range(16)])
        for _ in range(9):
            stable_mat.append([0.0 + rng_edge.gauss(0.0, 0.25) for _ in range(16)])
        stable_pbo = compute_pbo_cscv(stable_mat, max_combinations=1000, seed=42)
        assert stable_pbo is not None
        assert stable_pbo.pbo < 0.20
        assert stable_pbo.high_overfit_risk is False

    def test_pbo_large_s_uses_bounded_random_sampling_without_oom(self) -> None:
        """大 S（如 S=30，C(30,15)>1.55e8）严禁全量物化 combinations，按固定 seed 无放回抽样。"""
        rng = random.Random(11)
        mat = [[rng.gauss(0.0, 1.0) for _ in range(30)] for _ in range(4)]
        res1 = compute_pbo_cscv(mat, max_combinations=120, seed=99)
        res2 = compute_pbo_cscv(mat, max_combinations=120, seed=99)
        assert res1 is not None and res2 is not None
        assert res1 == res2
        assert res1.sampled is True
        assert res1.combinations_evaluated == 120
        assert res1.total_combinations == math.comb(30, 15)


class TestBackwardCompatibilityAndReportAlerts:
    def test_gate_policy_default_and_robustness_checks(self) -> None:
        default_gate = GatePolicy()
        assert default_gate.min_dsr == 0.95
        assert default_gate.max_pbo == 0.35
        ok_def, reasons_def = default_gate.check_robustness(dsr_prob=None, pbo=None)
        assert ok_def is False
        assert "dsr=None" in reasons_def and "pbo=None" in reasons_def

        disabled_gate = GatePolicy(min_dsr=None, max_pbo=None)
        ok, reasons = disabled_gate.check_robustness(dsr_prob=None, pbo=None)
        assert ok is True and reasons == []

        strict_gate = GatePolicy(min_dsr=0.80, max_pbo=0.40)
        assert strict_gate.to_dict()["min_dsr"] == 0.80
        assert strict_gate.to_dict()["max_pbo"] == 0.40

        ok_pass, r_pass = strict_gate.check_robustness(dsr_prob=0.90, pbo=0.25)
        assert ok_pass is True and r_pass == []

        ok_fail, r_fail = strict_gate.check_robustness(dsr_prob=0.60, pbo=0.55)
        assert ok_fail is False
        assert any("dsr=" in r for r in r_fail)
        assert any("pbo=" in r for r in r_fail)

        # Fail-Closed：启用阈值但指标缺失时判失败
        ok_none, r_none = strict_gate.check_robustness(dsr_prob=None, pbo=None)
        assert ok_none is False
        assert "dsr=None" in r_none and "pbo=None" in r_none

        with pytest.raises(ValueError, match="min_dsr"):
            GatePolicy(min_dsr=1.5)
        with pytest.raises(ValueError, match="max_pbo"):
            GatePolicy(max_pbo=-0.1)

    def test_validation_report_backward_compat_and_pbo_high_risk_warning(self, tmp_path: Path) -> None:
        grid = ParamGrid((ParamAxis("x", (1, 2)),))
        win = TimeRange("FULL", 100_000, 200_000, 50_000)
        gate = GatePolicy(min_round_trips=10, min_dsr=None, max_pbo=None)
        obj = ObjectiveSpec()

        # 1. 关闭 DSR/PBO 门控时不传 dsr / cscv_pbo / block_bootstrap 100% 向后兼容
        base_report = ValidationReport(
            strategy_name="CompatStrat",
            symbol="BTC/USDT:USDT",
            exec_timeframe="4h",
            full_window=win,
            config=ValidationConfig(grid=grid, gate=gate, objective=obj),
            grid_evals=(),
            plateau_candidates=(),
            stress_checks=(),
            ablation=None,
            walk_forward=None,
            rolling_slices=(),
            recommended_candidate=None,
            overall_verdict="PASS",
            verdict_reasons=("ok",),
        )
        assert base_report.dsr is None
        assert base_report.cscv_pbo is None
        assert base_report.block_bootstrap is None
        assert base_report.robustness_warnings() == ()

        # 2. 注入高 PBO (> 0.50) + DSR + Block Bootstrap，验证告警与序列化
        dsr = DSRResult(
            dsr_prob=0.62,
            z_score=0.31,
            raw_sharpe=0.12,
            expected_max_sharpe=0.09,
            sharpe_std_error=0.095,
            sample_count=120,
            n_trials=20,
            skewness=-0.1,
            excess_kurtosis=0.5,
            trial_sr_std=0.09,
        )
        high_pbo = PBOResult(
            pbo=0.68,
            median_logit=-0.42,
            prob_oos_loss=0.35,
            n_candidates=10,
            n_slices=16,
            combinations_evaluated=1000,
            total_combinations=12870,
            sampled=True,
            high_overfit_risk=True,
        )
        bb = MonteCarloSummary(
            iterations=500,
            seed=42,
            trade_count=40,
            compounding=True,
            p50_max_dd_pct=14.2,
            p95_max_dd_pct=28.5,
            p99_max_dd_pct=36.0,
            prob_net_loss=0.08,
            block_size=4,
        )
        rich_report = ValidationReport(
            strategy_name="RiskStrat",
            symbol="ETH/USDT:USDT",
            exec_timeframe="4h",
            full_window=win,
            config=ValidationConfig(grid=grid, gate=gate, objective=obj),
            grid_evals=(),
            plateau_candidates=(),
            stress_checks=(),
            ablation=None,
            walk_forward=None,
            rolling_slices=(),
            recommended_candidate=None,
            overall_verdict="WARN",
            verdict_reasons=("high_pbo_check",),
            dsr=dsr,
            cscv_pbo=high_pbo,
            block_bootstrap=bb,
        )

        warnings = rich_report.robustness_warnings()
        assert any("高过拟合风险告警" in w for w in warnings)

        md = render_markdown_report(rich_report)
        assert "统计稳健性审计" in md
        assert "高过拟合风险告警" in md
        assert "block_size=4" in md

        parsed_yaml = yaml.safe_load(render_candidate_yaml(rich_report))
        assert any("高过拟合风险告警" in w for w in parsed_yaml["robustness_warnings"])

        paths = save_validation_artifacts(rich_report, tmp_path, "rich_val")
        loaded_json = json.loads(paths["json"].read_text(encoding="utf-8"))
        assert loaded_json["cscv_pbo"]["high_overfit_risk"] is True
        assert loaded_json["block_bootstrap"]["block_size"] == 4
        assert loaded_json["dsr"]["n_trials"] == 20

    def test_extract_bar_returns_and_eval_summary_integration(self) -> None:
        curve = [
            EquityPoint(ts=1000, equity=Decimal("10000"), cash=Decimal("10000"), unrealized_pnl=ZERO, realized_pnl=ZERO, fees_paid=ZERO, funding_paid=ZERO, drawdown_pct=ZERO),
            EquityPoint(ts=2000, equity=Decimal("10200"), cash=Decimal("10200"), unrealized_pnl=ZERO, realized_pnl=Decimal("200"), fees_paid=ZERO, funding_paid=ZERO, drawdown_pct=ZERO),
            EquityPoint(ts=3000, equity=Decimal("9996"), cash=Decimal("9996"), unrealized_pnl=ZERO, realized_pnl=Decimal("-4"), fees_paid=ZERO, funding_paid=ZERO, drawdown_pct=Decimal("2")),
            EquityPoint(ts=4000, equity=Decimal("10495.8"), cash=Decimal("10495.8"), unrealized_pnl=ZERO, realized_pnl=Decimal("495.8"), fees_paid=ZERO, funding_paid=ZERO, drawdown_pct=ZERO),
        ]
        metrics = BacktestMetrics(
            initial_equity=Decimal("10000"),
            final_equity=Decimal("10495.8"),
            total_return=Decimal("495.8"),
            total_return_pct=Decimal("4.958"),
            annualized_return_pct=Decimal("10.0"),
            max_drawdown=Decimal("204"),
            max_drawdown_pct=Decimal("2.0"),
            max_drawdown_duration_bars=1,
            max_drawdown_duration_ms=1000,
            sharpe_ratio=1.2,
            sortino_ratio=1.5,
            calmar_ratio=2.4,
            total_fills=20,
            total_round_trips=10,
            win_rate=Decimal("0.6"),
            profit_factor=Decimal("1.5"),
            avg_win=Decimal("100"),
            avg_loss=Decimal("-50"),
            expectancy=Decimal("40"),
            max_consecutive_wins=3,
            max_consecutive_losses=1,
            total_fees_quote=Decimal("10"),
            total_funding_quote=ZERO,
            total_slippage_quote=ZERO,
            turnover_quote=Decimal("50000"),
            liquidation_count=0,
            bars_processed=4,
            periods_per_year=2190,
        )
        res = BacktestResult(metrics=metrics, equity_curve=curve, fills=[], round_trips=[], liquidations=[])

        bar_rets = extract_bar_returns(res, eval_start_ts=2000)
        assert len(bar_rets) == 2
        assert bar_rets[0] == pytest.approx((9996.0 - 10200.0) / 10200.0, rel=1e-9)
        assert bar_rets[1] == pytest.approx((10495.8 - 9996.0) / 9996.0, rel=1e-9)

        summary = summarize_backtest_result(
            coords=(0,),
            params={"a": 1},
            window_name="FULL",
            mode="standard",
            result=res,
            gate=GatePolicy(min_round_trips=5),
            objective=ObjectiveSpec(),
            elapsed_sec=0.01,
            eval_start_ts=2000,
        )
        assert summary.bar_returns == bar_rets
