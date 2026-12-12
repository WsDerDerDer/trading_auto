# -*- coding: utf-8 -*-
"""回测数据指纹与跨版本对比护栏单元测试（防数据/费率漂移假提升）。"""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
from decimal import Decimal
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import pytest

from exbacktest.models import Bar, FeeSchedule, FillConfig, FundingEvent, IntraBarPath, MarketFillTiming
from exbacktest.validation import (
    DSRResult,
    EvalSummary,
    ParamAxis,
    ParamGrid,
    PBOResult,
    RunComparisonResult,
    StressCheckResult,
    TimeRange,
    ValidationConfig,
    ValidationFingerprint,
    ValidationReport,
    assemble_validation_report,
    build_run_fingerprint,
    build_validation_fingerprint,
    compare_validation_runs,
    compute_code_hash,
    compute_cost_model_hash,
    compute_data_content_hash,
    render_candidate_yaml,
    render_markdown_report,
    save_validation_artifacts,
)


def _sample_bars(n: int = 5, *, symbol: str = "BTCUSDT", timeframe: str = "1h") -> List[Bar]:
    base_ts = 1_700_000_000_000
    bars: List[Bar] = []
    for i in range(n):
        price = Decimal("30000") + Decimal(i * 100)
        bars.append(
            Bar(
                ts=base_ts + i * 3_600_000,
                open=price,
                high=price + Decimal("150"),
                low=price - Decimal("80"),
                close=price + Decimal("50"),
                volume=Decimal("12.5") + Decimal(i),
                symbol=symbol,
                timeframe=timeframe,
            )
        )
    return bars


def _make_eval(
    *,
    ret: float = 25.0,
    dd: float = 8.0,
    sharpe: float = 1.8,
    wr: float = 55.0,
    pf: float = 2.1,
    calmar: float = 3.0,
    mode: str = "standard",
) -> EvalSummary:
    return EvalSummary(
        coords=(0,),
        params={"ema_fast": 12},
        window_name="full",
        mode=mode,
        total_return_pct=ret,
        max_drawdown_pct=dd,
        profit_factor=pf,
        calmar_ratio=calmar,
        sharpe_ratio=sharpe,
        win_rate_pct=wr,
        total_round_trips=42,
        liquidation_count=0,
        initial_equity=10000.0,
        final_equity=10000.0 * (1.0 + ret / 100.0),
        round_trip_pnls=(100.0, -40.0),
        round_trip_returns=(0.01, -0.004),
        passed_gate=True,
        gate_reasons=(),
        raw_score=0.65,
        elapsed_sec=0.12,
    )


def _make_report(
    *,
    symbol: str = "BTCUSDT",
    timeframe: str = "1h",
    ret: float = 25.0,
    dd: float = 8.0,
    sharpe: float = 1.8,
    wr: float = 55.0,
    pf: float = 2.1,
    dsr_prob: Optional[float] = 0.85,
    pbo: Optional[float] = 0.22,
    fingerprint: Optional[ValidationFingerprint] = None,
) -> ValidationReport:
    grid = ParamGrid(axes=(ParamAxis("ema_fast", (12, 20)),))
    cfg = ValidationConfig(grid=grid)
    window = TimeRange(
        name="full",
        warmup_start_ts=1_700_000_000_000,
        eval_start_ts=1_700_086_400_000,
        eval_end_ts=1_702_678_400_000,
    )
    std_ev = _make_eval(ret=ret, dd=dd, sharpe=sharpe, wr=wr, pf=pf, mode="standard")
    str_ev = _make_eval(ret=ret * 0.8, dd=dd * 1.1, sharpe=sharpe * 0.9, wr=wr - 2.0, pf=pf * 0.9, mode="stress")
    sc = StressCheckResult(
        coords=(0,),
        params={"ema_fast": 12},
        standard_eval=std_ev,
        stress_eval=str_ev,
        stress_retention_ratio=0.8,
        passed_stress_gate=True,
    )
    dsr_obj = (
        DSRResult(
            raw_sharpe=sharpe,
            expected_max_sharpe=0.5,
            sharpe_std_error=0.05,
            z_score=1.04,
            dsr_prob=dsr_prob,
            sample_count=500,
            n_trials=10,
            trial_sr_std=0.2,
            skewness=0.1,
            excess_kurtosis=0.3,
        )
        if dsr_prob is not None
        else None
    )
    pbo_obj = (
        PBOResult(
            pbo=pbo,
            median_logit=0.4,
            prob_oos_loss=0.15,
            n_candidates=10,
            n_slices=8,
            combinations_evaluated=70,
            total_combinations=70,
            sampled=False,
            high_overfit_risk=(pbo > 0.5),
        )
        if pbo is not None
        else None
    )
    return ValidationReport(
        strategy_name="demo_trend",
        symbol=symbol,
        exec_timeframe=timeframe,
        full_window=window,
        config=cfg,
        grid_evals=(std_ev,),
        plateau_candidates=(),
        stress_checks=(sc,),
        ablation=None,
        walk_forward=None,
        rolling_slices=(),
        recommended_candidate=sc,
        overall_verdict="PASS",
        verdict_reasons=("ok",),
        git_commit="abc1234",
        generated_at_utc="2026-12-12T00:00:00Z",
        dsr=dsr_obj,
        cscv_pbo=pbo_obj,
        fingerprint=fingerprint,
    )


class TestComparisonStdlibOnly:
    def test_comparison_module_uses_stdlib_only_no_numpy_or_scipy(self) -> None:
        """硬断言：comparison.py 严格仅使用 Python 标准库，零 numpy/scipy/第三方依赖。"""
        src_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "exbacktest"
            / "validation"
            / "comparison.py"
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
            assert non_stdlib == set(), f"comparison.py 存在非标准库导入: {non_stdlib}"


class TestFingerprints:
    def test_data_content_hash_deterministic_and_input_type_consistent(self) -> None:
        bars = _sample_bars(6)
        dict_bars = [
            {
                "ts_ms": b.ts,
                "open": str(b.open) + ".00",
                "high": float(b.high),
                "low": b.low,
                "close": str(b.close),
                "volume": float(b.volume),
                "symbol": b.symbol,
                "timeframe": b.timeframe,
            }
            for b in bars
        ]
        h1 = compute_data_content_hash(bars)
        h2 = compute_data_content_hash(bars)
        h3 = compute_data_content_hash(dict_bars)
        assert len(h1) == 64
        assert h1 == h2 == h3

    def test_data_content_hash_sensitive_to_add_remove_tamper_and_funding(self) -> None:
        bars = _sample_bars(5)
        h_base = compute_data_content_hash(bars)

        # 删除一根 K 线
        assert compute_data_content_hash(bars[:-1]) != h_base

        # 新增一根 K 线
        extra_bar = Bar(
            ts=bars[-1].ts + 3_600_000,
            open=Decimal("30500"),
            high=Decimal("30650"),
            low=Decimal("30400"),
            close=Decimal("30550"),
            volume=Decimal("18.5"),
            symbol="BTCUSDT",
            timeframe="1h",
        )
        assert compute_data_content_hash(bars + [extra_bar]) != h_base

        # 篡改单根 K 线收盘价
        tampered = list(bars)
        b2 = tampered[2]
        tampered[2] = Bar(
            ts=b2.ts,
            open=b2.open,
            high=b2.high,
            low=b2.low,
            close=b2.close + Decimal("0.01"),
            volume=b2.volume,
            symbol=b2.symbol,
            timeframe=b2.timeframe,
        )
        assert compute_data_content_hash(tampered) != h_base

        # 变更资金费率事件
        fe = [FundingEvent(ts=bars[0].ts, symbol="BTCUSDT", rate=Decimal("0.0001"))]
        assert compute_data_content_hash(bars, funding_events=fe) != h_base

        # 变更标的或周期
        assert compute_data_content_hash(bars, symbol="ETHUSDT", timeframe="1h") != h_base
        assert compute_data_content_hash(bars, symbol="BTCUSDT", timeframe="4h") != h_base

    def test_cost_model_hash_sensitive_to_fee_slippage_and_key_order_invariant(self) -> None:
        h_a = compute_cost_model_hash(
            {"maker_fee": Decimal("0.00020"), "taker_fee": Decimal("0.0005"), "slippage_bp": 2},
            funding_enabled=True,
            initial_equity=Decimal("10000"),
            leverage=3,
        )
        h_b = compute_cost_model_hash(
            {"slippage_bp": Decimal("2.0"), "taker_fee": 0.0005, "maker_fee": 0.0002},
            leverage=Decimal("3.0"),
            initial_equity=10000.0,
            funding_enabled=True,
        )
        assert len(h_a) == 64
        assert h_a == h_b

        # 修改 taker 手续费
        h_fee = compute_cost_model_hash(
            {"maker_fee": Decimal("0.0002"), "taker_fee": Decimal("0.0004"), "slippage_bp": 2},
            funding_enabled=True,
            initial_equity=Decimal("10000"),
            leverage=3,
        )
        assert h_fee != h_a

        # 修改滑点
        h_slip = compute_cost_model_hash(
            {"maker_fee": Decimal("0.0002"), "taker_fee": Decimal("0.0005"), "slippage_bp": 5},
            funding_enabled=True,
            initial_equity=Decimal("10000"),
            leverage=3,
        )
        assert h_slip != h_a

        # 修改资金费率开关
        h_fund = compute_cost_model_hash(
            {"maker_fee": Decimal("0.0002"), "taker_fee": Decimal("0.0005"), "slippage_bp": 2},
            funding_enabled=False,
            initial_equity=Decimal("10000"),
            leverage=3,
        )
        assert h_fund != h_a

        # FillConfig / FeeSchedule 对象支持
        fc1 = FillConfig(
            intra_bar_path=IntraBarPath.PESSIMISTIC,
            market_fill_timing=MarketFillTiming.NEXT_OPEN,
            spread_bp=Decimal("2"),
            taker_slippage_bp=Decimal("3"),
        )
        fc2 = FillConfig(
            intra_bar_path=IntraBarPath.HEURISTIC,
            market_fill_timing=MarketFillTiming.NEXT_OPEN,
            spread_bp=Decimal("2"),
            taker_slippage_bp=Decimal("3"),
        )
        fs = FeeSchedule(maker_rate=Decimal("0.0002"), taker_rate=Decimal("0.0005"))
        assert compute_cost_model_hash(fill_config=fc1, fee_schedule=fs) != compute_cost_model_hash(
            fill_config=fc2, fee_schedule=fs
        )

    def test_code_hash_file_directory_and_fallback(self, tmp_path: Path) -> None:
        strat_file = tmp_path / "my_strategy.py"
        strat_file.write_text("def signal(x):\n    return x > 0\n", encoding="utf-8")
        h1 = compute_code_hash(source_paths=[strat_file])
        h2 = compute_code_hash(source_paths=tmp_path)
        assert len(h1) == 64
        assert len(h2) == 64

        strat_file.write_text("def signal(x):\n    return x > 1\n", encoding="utf-8")
        assert compute_code_hash(source_paths=[strat_file]) != h1
        assert compute_code_hash(source_paths=tmp_path) != h2

        # 显式 git_commit 回退
        assert compute_code_hash(git_commit="a924481") == "a924481"

        # 无源码且无法解析 git HEAD 时安全回退 "unknown"。
        # 注意：不能只用空目录验证，因为 git 会向上级目录回溯，
        # 若临时目录的某个祖先目录本身是仓库（常见于把 HOME 初始化为仓库的机器），
        # 仍会解析出 commit；这里改用不存在的目录，确保 git 调用必然失败。
        non_git = tmp_path / "not_a_repo_placeholder"
        assert compute_code_hash(repo_root=non_git) == "unknown"

    def test_validation_fingerprint_frozen_and_roundtrip(self) -> None:
        bars = _sample_bars(4)
        fp = build_validation_fingerprint(
            bars=bars,
            maker_fee=Decimal("0.0002"),
            taker_fee=Decimal("0.0005"),
            slippage_bp=Decimal("3"),
            funding_enabled=True,
            initial_equity=Decimal("10000"),
            leverage=2,
            git_commit="a924481",
        )
        assert fp.symbol == "BTCUSDT"
        assert fp.timeframe == "1h"
        assert fp.bar_count == 4
        assert fp.start_ts_ms == bars[0].ts
        assert fp.end_ts_ms == bars[-1].ts
        assert fp.schema_version == "1.0"

        with pytest.raises(FrozenInstanceError):
            fp.symbol = "ETHUSDT"  # type: ignore[misc]

        payload = fp.to_dict()
        restored = ValidationFingerprint.from_dict(json.loads(json.dumps(payload, allow_nan=False)))
        assert restored == fp


class TestCompareValidationRuns:
    def _shared_fp(self, *, code_hash: str = "v1") -> ValidationFingerprint:
        return build_validation_fingerprint(
            bars=_sample_bars(5),
            maker_fee=Decimal("0.0002"),
            taker_fee=Decimal("0.0005"),
            slippage_bp=Decimal("3"),
            funding_enabled=True,
            initial_equity=Decimal("10000"),
            leverage=2,
            code_hash=code_hash,
        )

    def test_comparable_improved_regressed_and_neutral_verdicts(self) -> None:
        fp_base = self._shared_fp(code_hash="code_v1")
        fp_cand = self._shared_fp(code_hash="code_v2")

        base_report = _make_report(
            ret=20.0, dd=10.0, sharpe=1.5, wr=52.0, dsr_prob=0.80, pbo=0.30, fingerprint=fp_base
        )
        better_report = _make_report(
            ret=32.0, dd=7.5, sharpe=2.1, wr=58.0, dsr_prob=0.92, pbo=0.18, fingerprint=fp_cand
        )
        worse_report = _make_report(
            ret=12.0, dd=15.0, sharpe=0.9, wr=46.0, dsr_prob=0.60, pbo=0.45, fingerprint=fp_cand
        )
        same_report = _make_report(
            ret=20.0, dd=10.0, sharpe=1.5, wr=52.0, dsr_prob=0.80, pbo=0.30, fingerprint=fp_cand
        )

        res_imp = compare_validation_runs(base_report, better_report)
        assert isinstance(res_imp, RunComparisonResult)
        assert res_imp.comparable is True
        assert res_imp.verdict == "improved"
        assert res_imp.mismatch_reasons == ()
        assert res_imp.code_changed is True
        assert res_imp.sharpe_delta == pytest.approx(0.6)
        assert res_imp.return_delta == pytest.approx(12.0)
        assert res_imp.max_drawdown_delta == pytest.approx(-2.5)
        assert res_imp.win_rate_delta == pytest.approx(6.0)
        assert res_imp.dsr_delta == pytest.approx(0.12)
        assert res_imp.pbo_delta == pytest.approx(-0.12)

        res_reg = compare_validation_runs(base_report, worse_report)
        assert res_reg.comparable is True
        assert res_reg.verdict == "regressed"
        assert res_reg.sharpe_delta == pytest.approx(-0.6)
        assert res_reg.return_delta == pytest.approx(-8.0)

        res_neu = compare_validation_runs(base_report, same_report)
        assert res_neu.comparable is True
        assert res_neu.verdict == "neutral"
        assert res_neu.sharpe_delta == 0.0
        assert res_neu.return_delta == 0.0

    def test_data_hash_mismatch_blocks_fake_improvement_and_strict_raises(self) -> None:
        bars_a = _sample_bars(5)
        bars_b = _sample_bars(6)
        fp_a = build_validation_fingerprint(
            bars=bars_a, maker_fee=Decimal("0.0002"), taker_fee=Decimal("0.0005"), code_hash="v1"
        )
        fp_b = build_validation_fingerprint(
            bars=bars_b, maker_fee=Decimal("0.0002"), taker_fee=Decimal("0.0005"), code_hash="v2"
        )

        # candidate 指标看似大幅提升，但数据指纹不同，必须强制拦截为 incomparable
        base = _make_report(ret=10.0, dd=12.0, sharpe=1.0, fingerprint=fp_a)
        cand = _make_report(ret=80.0, dd=3.0, sharpe=4.5, fingerprint=fp_b)

        res = compare_validation_runs(base, cand)
        assert res.comparable is False
        assert res.verdict == "incomparable"
        assert any("data_content_hash" in r for r in res.mismatch_reasons)

        with pytest.raises(ValueError, match="data_content_hash"):
            compare_validation_runs(base, cand, strict=True)

    def test_cost_model_hash_mismatch_blocks_fake_improvement_and_strict_raises(self) -> None:
        bars = _sample_bars(5)
        fp_high_fee = build_validation_fingerprint(
            bars=bars, maker_fee=Decimal("0.0002"), taker_fee=Decimal("0.0005"), slippage_bp=3, code_hash="v1"
        )
        fp_low_fee = build_validation_fingerprint(
            bars=bars, maker_fee=Decimal("0.0000"), taker_fee=Decimal("0.0001"), slippage_bp=0, code_hash="v2"
        )

        base = _make_report(ret=15.0, sharpe=1.2, fingerprint=fp_high_fee)
        cand = _make_report(ret=45.0, sharpe=2.8, fingerprint=fp_low_fee)

        res = compare_validation_runs(base, cand)
        assert res.comparable is False
        assert res.verdict == "incomparable"
        assert any("cost_model_hash" in r for r in res.mismatch_reasons)

        with pytest.raises(ValueError, match="cost_model_hash"):
            compare_validation_runs(base, cand, strict=True)

    def test_symbol_timeframe_or_missing_fingerprint_marks_incomparable(self) -> None:
        fp_btc_1h = self._shared_fp()
        fp_eth_1h = ValidationFingerprint(
            code_hash=fp_btc_1h.code_hash,
            data_content_hash=fp_btc_1h.data_content_hash,
            cost_model_hash=fp_btc_1h.cost_model_hash,
            symbol="ETHUSDT",
            timeframe="1h",
            bar_count=5,
        )
        fp_btc_4h = ValidationFingerprint(
            code_hash=fp_btc_1h.code_hash,
            data_content_hash=fp_btc_1h.data_content_hash,
            cost_model_hash=fp_btc_1h.cost_model_hash,
            symbol="BTCUSDT",
            timeframe="4h",
            bar_count=5,
        )

        base = _make_report(fingerprint=fp_btc_1h)
        cand_sym = _make_report(symbol="ETHUSDT", fingerprint=fp_eth_1h)
        cand_tf = _make_report(timeframe="4h", fingerprint=fp_btc_4h)
        cand_no_fp = _make_report(fingerprint=None)

        res_sym = compare_validation_runs(base, cand_sym)
        assert res_sym.comparable is False
        assert res_sym.verdict == "incomparable"
        assert any("symbol" in r for r in res_sym.mismatch_reasons)

        res_tf = compare_validation_runs(base, cand_tf)
        assert res_tf.comparable is False
        assert res_tf.verdict == "incomparable"
        assert any("timeframe" in r for r in res_tf.mismatch_reasons)

        res_missing = compare_validation_runs(base, cand_no_fp)
        assert res_missing.comparable is False
        assert res_missing.verdict == "incomparable"
        assert any("fingerprint" in r for r in res_missing.mismatch_reasons)

        with pytest.raises(ValueError):
            compare_validation_runs(base, cand_no_fp, strict=True)

    def test_supports_report_and_dict_inputs_and_renders_markdown(self) -> None:
        fp = self._shared_fp()
        base = _make_report(ret=20.0, dd=10.0, sharpe=1.5, fingerprint=fp)
        cand = _make_report(ret=30.0, dd=8.0, sharpe=2.0, fingerprint=fp)

        base_dict: Dict[str, Any] = json.loads(json.dumps(base.to_dict(), allow_nan=False))
        cand_dict: Dict[str, Any] = json.loads(json.dumps(cand.to_dict(), allow_nan=False))

        res_obj = compare_validation_runs(base, cand)
        res_dict = compare_validation_runs(base_dict, cand_dict)
        res_mixed = compare_validation_runs(base_dict, cand)

        assert res_dict.comparable is True
        assert res_dict.verdict == "improved"
        assert res_dict.sharpe_delta == res_obj.sharpe_delta
        assert res_dict.return_delta == res_obj.return_delta
        assert res_mixed.verdict == "improved"

        md = res_dict.render_markdown()
        assert "回测跨版本对比审计报告" in md
        assert "`improved`" in md
        assert "data_content_hash" in md
        assert "cost_model_hash" in md
        assert "Sharpe Ratio" in md


class TestBackwardCompatibilityAndIntegration:
    def test_validation_report_default_backward_compatible_and_markdown_rendering(
        self, tmp_path: Path
    ) -> None:
        # 旧构造方式不传 fingerprint 仍 100% 兼容
        legacy_report = _make_report(fingerprint=None)
        assert legacy_report.fingerprint is None
        legacy_dict = legacy_report.to_dict()
        assert legacy_dict["fingerprint"] is None
        legacy_md = render_markdown_report(legacy_report)
        assert "回测数据指纹" not in legacy_md

        # 携带 fingerprint 时在 JSON / Markdown / YAML 中完整呈现
        fp = build_validation_fingerprint(
            bars=_sample_bars(5),
            maker_fee=Decimal("0.0002"),
            taker_fee=Decimal("0.0005"),
            slippage_bp=3,
            git_commit="a924481",
        )
        fp_report = _make_report(fingerprint=fp)
        assert fp_report.to_dict()["fingerprint"] == fp.to_dict()

        md = render_markdown_report(fp_report)
        assert "回测数据指纹" in md
        assert fp.code_hash[:12] in md
        assert f"contentHash={fp.data_content_hash[:12]}" in md
        assert f"cost_model_hash={fp.cost_model_hash[:12]}" in md

        yaml_text = render_candidate_yaml(fp_report)
        assert fp.data_content_hash in yaml_text
        assert fp.cost_model_hash in yaml_text

        paths = save_validation_artifacts(fp_report, tmp_path, "fp_demo")
        saved_json = json.loads(paths["json"].read_text(encoding="utf-8"))
        assert saved_json["fingerprint"]["data_content_hash"] == fp.data_content_hash

    def test_runner_auto_populates_fingerprint(self) -> None:
        bars = _sample_bars(5)
        grid = ParamGrid(axes=(ParamAxis("ema_fast", (12, 20)),))
        cfg = ValidationConfig(grid=grid)
        window = TimeRange(
            name="full",
            warmup_start_ts=bars[0].ts,
            eval_start_ts=bars[0].ts,
            eval_end_ts=bars[-1].ts,
        )
        ev = _make_eval()
        sc = StressCheckResult(
            coords=(0,),
            params={"ema_fast": 12},
            standard_eval=ev,
            stress_eval=ev,
            stress_retention_ratio=1.0,
            passed_stress_gate=True,
        )

        direct_fp = build_run_fingerprint(
            bars=bars,
            config=cfg,
            maker_fee=Decimal("0.0002"),
            taker_fee=Decimal("0.0005"),
            git_commit="a924481",
            symbol="BTCUSDT",
            timeframe="1h",
        )
        assembled = assemble_validation_report(
            strategy_name="demo_trend",
            symbol="BTCUSDT",
            exec_timeframe="1h",
            full_window=window,
            config=cfg,
            grid_evals=(ev,),
            plateau_candidates=(),
            stress_checks=(sc,),
            ablation=None,
            walk_forward=None,
            rolling_slices=(),
            recommended_candidate=sc,
            overall_verdict="PASS",
            verdict_reasons=("ok",),
            git_commit="a924481",
            bars=bars,
            maker_fee=Decimal("0.0002"),
            taker_fee=Decimal("0.0005"),
        )
        assert assembled.fingerprint == direct_fp
        assert assembled.fingerprint.bar_count == 5
