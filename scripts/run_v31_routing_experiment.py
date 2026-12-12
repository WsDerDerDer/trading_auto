# -*- coding: utf-8 -*-
"""v3.1-v2 Quantitative Dynamic Routing Full 2021-2026 Experiment Runner.

Executes the complete Step 4 fixed experiment matrix on SOXL 2021-2026 (6Y OOS):
- Core 2-State Mapping: RBOT_ALWAYS_ON (NORMAL -> RBOT+DMRR 50/50, BEAR_CRASH -> RBOT+BBSS 50/50)
- Baselines: B0_Single_RBOT, B1_Static_Equal_3Strat, B2_SlowDailyGate_3Strat, B2_Gate_RBOT_AlwaysOn
- Candidates: M1_2State_Eq, M1_2State_IV, M1_3State_Eq, M1_3State_IV,
              M2_1d_2State_Eq, M2_1d_2State_MAP, M2_1d_3State_Eq,
              M2_4h_2State_Eq, M2_4h_3State_Eq
- Dual Execution Modes: CONTINUOUS_PERP & STRICT_EQUITY_GAP
- Stress Tests: 2x Cost, EXTREME_NEG_BEAR funding (-0.05%/8h), M1 +/-15% perturbation
- Yearly Breakdown (2021-2026) and M2 HMM diagnostics embedded in output.
- Saves full structured JSON summary to /tmp/v31_routing_results_v2.json.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exbacktest.models import FillConfig  # noqa: E402
from exbacktest.validation.runner import finalize_script_validation_run  # noqa: E402
from execution.portfolio_runner import (  # noqa: E402
    PortfolioRunner,
    PortfolioRunResult,
    compute_shadow_daily_returns,
)
from routing.m1_state_machine import CausalM1Router, M1FrozenCalibration  # noqa: E402
from routing.m2_causal_hmm import CausalExpandingHMMRouter  # noqa: E402
from routing.types import (  # noqa: E402
    ALL_STRATEGY_IDS,
    AllocationDecision,
    FundingProfile,
    RegimeState,
    WeightMode,
)
from routing.weight_allocator import WeightAllocator  # noqa: E402
from strategies.macro_regime_gate import MacroGateConfig, MacroRegime, MacroRegimeGate  # noqa: E402
from strategies.soxl_data import CausalMarketFeed, EvalWindow  # noqa: E402
from strategies.twelvedata_replay import (  # noqa: E402
    DEFAULT_TWELVEDATA_JSON,
    load_twelvedata_multiyear,
)


def _utc_ms(iso_str: str) -> int:
    dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone(timezone.utc)
    return int(dt.timestamp() * 1000)


def _build_full_6y_window() -> EvalWindow:
    return EvalWindow(
        name="FULL_6Y_2021_2026",
        label="2021-2026 Full 6-Year OOS",
        eval_start_ts=_utc_ms("2021-01-01T00:00:00Z"),
        eval_end_decision_ts=_utc_ms("2026-12-08T23:59:59Z"),
        warmup_start_ts=_utc_ms("2020-10-16T00:00:00Z"),
    )


def _make_b0_rbot_router() -> Callable[[int], AllocationDecision]:
    def _eval(ts: int) -> AllocationDecision:
        return AllocationDecision(
            as_of_ts=ts,
            regime=RegimeState.NORMAL,
            active_strategies=("RBOT",),
            weights={"RBOT": 1.0, "DMRR": 0.0, "BBSS": 0.0},
            reason="baseline_single_rbot",
        )
    return _eval


def _make_b1_static_eq3_router() -> Callable[[int], AllocationDecision]:
    w = 1.0 / 3.0
    def _eval(ts: int) -> AllocationDecision:
        return AllocationDecision(
            as_of_ts=ts,
            regime=RegimeState.NORMAL,
            active_strategies=("RBOT", "DMRR", "BBSS"),
            weights={"RBOT": w, "DMRR": w, "BBSS": w},
            reason="baseline_static_eq3",
        )
    return _eval


def _make_b2_slow_daily_gate_router(gate: MacroRegimeGate) -> Callable[[int], AllocationDecision]:
    def _eval(ts: int) -> AllocationDecision:
        dec = gate.evaluate(ts)
        if dec.regime == MacroRegime.BEAR:
            w = 1.0 / 3.0
            return AllocationDecision(
                as_of_ts=ts,
                regime=RegimeState.BEAR_CRASH,
                active_strategies=("RBOT", "DMRR", "BBSS"),
                weights={"RBOT": w, "DMRR": w, "BBSS": w},
                reason=dec.reason,
            )
        return AllocationDecision(
            as_of_ts=ts,
            regime=RegimeState.NORMAL,
            active_strategies=("RBOT", "DMRR"),
            weights={"RBOT": 0.5, "DMRR": 0.5, "BBSS": 0.0},
            reason=dec.reason,
        )
    return _eval


def _make_b2_gate_rbot_always_on_router(gate: MacroRegimeGate) -> Callable[[int], AllocationDecision]:
    """B2 baseline under RBOT_ALWAYS_ON mapping: NORMAL -> (RBOT, DMRR) 50/50, BEAR -> (RBOT, BBSS) 50/50."""
    def _eval(ts: int) -> AllocationDecision:
        dec = gate.evaluate(ts)
        if dec.regime == MacroRegime.BEAR:
            return AllocationDecision(
                as_of_ts=ts,
                regime=RegimeState.BEAR_CRASH,
                active_strategies=("RBOT", "BBSS"),
                weights={"RBOT": 0.5, "DMRR": 0.0, "BBSS": 0.5},
                reason=dec.reason,
            )
        return AllocationDecision(
            as_of_ts=ts,
            regime=RegimeState.NORMAL,
            active_strategies=("RBOT", "DMRR"),
            weights={"RBOT": 0.5, "DMRR": 0.5, "BBSS": 0.0},
            reason=dec.reason,
        )
    return _eval


def _print_row(res: PortfolioRunResult, tag: str = "") -> None:
    d = res.to_summary_dict()
    prefix = f"[{tag}] " if tag else ""
    print(
        f"{prefix}{d['label']:24s} | ret={d['total_return_pct']:+8.2f}% | "
        f"CAGR={d['cagr_pct']:+6.2f}% | DD={d['max_drawdown_pct']:6.2f}% | "
        f"Calmar={d['calmar_ratio']:6.3f} | Sharpe={d['sharpe_ratio']:5.2f} | "
        f"PF={d['profit_factor']:5.2f} | RT={d['total_round_trips']:4d} | "
        f"Liq={d['liquidation_count']} | Sw={d['regime_switches']:3d} | "
        f"Fund={d['total_funding_pnl']:+8.2f}",
        flush=True,
    )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run v3.1-v2 dynamic routing experiment matrix.")
    parser.add_argument("--output-json", type=Path, default=Path("/tmp/v31_routing_results_v2.json"))
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--strict-compare", action="store_true")
    args = parser.parse_args(argv)
    t0 = time.time()
    print("Loading TwelveData multi-year SOXL snapshot...", flush=True)
    snap, daily_map = load_twelvedata_multiyear(DEFAULT_TWELVEDATA_JSON)
    feed = CausalMarketFeed.from_snapshot(snap)
    window = _build_full_6y_window()
    soxl_daily = daily_map["SOXL"]
    bars_4h = snap.bars_by_tf["4h"]

    # Objective market-level bear indicator for uniform funding rate across all models
    macro_gate = MacroRegimeGate(
        soxx_daily=daily_map["SOXX"],
        soxl_daily=soxl_daily,
        qqq_daily=daily_map["QQQ"],
        spy_daily=daily_map["SPY"],
        config=MacroGateConfig(),
    )

    def market_bear_fn(ts: int) -> bool:
        return macro_gate.evaluate(ts).regime == MacroRegime.BEAR

    # Calibrate M1 strictly on [2010-01-01, 2020-12-31]
    m1_calib = M1FrozenCalibration.fit_frozen(soxl_daily)
    print(f"M1 Frozen Calibration (2010-2020, N={m1_calib.sample_count}): {m1_calib.to_dict()}", flush=True)

    # Pre-instantiate reusable routers (M2 caches expanding-window EM fits across resets)
    oos_start = window.eval_start_ts
    m1_2s = CausalM1Router(soxl_daily, bars_4h, calibration=m1_calib, n_states=2)
    m1_3s = CausalM1Router(soxl_daily, bars_4h, calibration=m1_calib, n_states=3)

    print("Initializing M2 Expanding-Window HMM routers (v3.1-v2 pure numpy + logsumexp)...", flush=True)
    m2_1d_2s_hyst = CausalExpandingHMMRouter(
        timeframe="1d", daily_bars=soxl_daily, n_states=2, use_hysteresis=True, oos_start_ts=oos_start
    )
    m2_1d_2s_map = CausalExpandingHMMRouter(
        timeframe="1d", daily_bars=soxl_daily, n_states=2, use_hysteresis=False, oos_start_ts=oos_start
    )
    m2_1d_3s_hyst = CausalExpandingHMMRouter(
        timeframe="1d", daily_bars=soxl_daily, n_states=3, use_hysteresis=True, oos_start_ts=oos_start
    )
    m2_4h_2s_hyst = CausalExpandingHMMRouter(
        timeframe="4h", bars_4h=bars_4h, n_states=2, use_hysteresis=True, oos_start_ts=oos_start
    )
    m2_4h_3s_hyst = CausalExpandingHMMRouter(
        timeframe="4h", bars_4h=bars_4h, n_states=3, use_hysteresis=True, oos_start_ts=oos_start
    )

    # Precompute independent 1x Shadow Equity Streams for CAUSAL_INV_VOL
    print("Precomputing independent 1x Shadow Equity Streams (CONTINUOUS_PERP & STRICT_EQUITY_GAP)...", flush=True)
    shadow_cp = compute_shadow_daily_returns(
        snap, feed, window, continuous_perp=True, cost_multiplier=1.0, market_bear_fn=market_bear_fn
    )
    shadow_eg = compute_shadow_daily_returns(
        snap, feed, window, continuous_perp=False, cost_multiplier=1.0, market_bear_fn=market_bear_fn
    )
    shadow_cp_2x = compute_shadow_daily_returns(
        snap, feed, window, continuous_perp=True, cost_multiplier=2.0, market_bear_fn=market_bear_fn
    )

    def _run_model(
        runner: PortfolioRunner,
        label: str,
        router_obj: Any,
        *,
        weight_mode: WeightMode = WeightMode.ACTIVE_EQUAL,
        shadow_rets: Optional[Dict[str, Any]] = None,
        enabled_strategies: Tuple[str, ...] = ALL_STRATEGY_IDS,
    ) -> PortfolioRunResult:
        if hasattr(router_obj, "reset"):
            router_obj.reset()
        router_fn = router_obj.evaluate if hasattr(router_obj, "evaluate") else router_obj
        allocator = (
            WeightAllocator(WeightMode.CAUSAL_INV_VOL, shadow_daily_returns=shadow_rets, lookback_days=60)
            if weight_mode == WeightMode.CAUSAL_INV_VOL
            else WeightAllocator(WeightMode.ACTIVE_EQUAL)
        )
        return runner.run(
            router_fn=router_fn,
            weight_allocator=allocator,
            enabled_strategies=enabled_strategies,
            label=label,
        )

    b0_fn = _make_b0_rbot_router()
    b1_fn = _make_b1_static_eq3_router()
    b2_fn = _make_b2_slow_daily_gate_router(macro_gate)
    b2_rbot_on_fn = _make_b2_gate_rbot_always_on_router(macro_gate)

    model_specs: List[Tuple[str, Any, WeightMode, Tuple[str, ...]]] = [
        ("B0_Single_RBOT", b0_fn, WeightMode.ACTIVE_EQUAL, ("RBOT",)),
        ("B1_Static_Equal_3Strat", b1_fn, WeightMode.ACTIVE_EQUAL, ALL_STRATEGY_IDS),
        ("B2_SlowDailyGate_3Strat", b2_fn, WeightMode.ACTIVE_EQUAL, ALL_STRATEGY_IDS),
        ("B2_Gate_RBOT_AlwaysOn", b2_rbot_on_fn, WeightMode.ACTIVE_EQUAL, ALL_STRATEGY_IDS),
        ("M1_2State_Eq", m1_2s, WeightMode.ACTIVE_EQUAL, ALL_STRATEGY_IDS),
        ("M1_2State_IV", m1_2s, WeightMode.CAUSAL_INV_VOL, ALL_STRATEGY_IDS),
        ("M1_3State_Eq", m1_3s, WeightMode.ACTIVE_EQUAL, ALL_STRATEGY_IDS),
        ("M1_3State_IV", m1_3s, WeightMode.CAUSAL_INV_VOL, ALL_STRATEGY_IDS),
        ("M2_1d_2State_Eq", m2_1d_2s_hyst, WeightMode.ACTIVE_EQUAL, ALL_STRATEGY_IDS),
        ("M2_1d_2State_MAP", m2_1d_2s_map, WeightMode.ACTIVE_EQUAL, ALL_STRATEGY_IDS),
        ("M2_1d_3State_Eq", m2_1d_3s_hyst, WeightMode.ACTIVE_EQUAL, ALL_STRATEGY_IDS),
        ("M2_4h_2State_Eq", m2_4h_2s_hyst, WeightMode.ACTIVE_EQUAL, ALL_STRATEGY_IDS),
        ("M2_4h_3State_Eq", m2_4h_3s_hyst, WeightMode.ACTIVE_EQUAL, ALL_STRATEGY_IDS),
    ]

    results: Dict[str, Any] = {
        "metadata": {
            "version": "v3.1-v2",
            "routing_mapping": "RBOT_ALWAYS_ON",
            "window": window.to_dict(),
            "m1_frozen_calibration": m1_calib.to_dict(),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "CONTINUOUS_PERP": {},
        "STRICT_EQUITY_GAP": {},
        "STRESS_2X_COST": {},
        "STRESS_EXTREME_NEG_BEAR": {},
        "STRESS_M1_PERTURB": {},
        "M2_DIAGNOSTICS": {},
    }

    # 1. Primary Matrix: CONTINUOUS_PERP
    print("\n================ 1. CONTINUOUS_PERP (2021-2026) ================", flush=True)
    runner_cp = PortfolioRunner(
        snap, feed, window, continuous_perp=True, cost_multiplier=1.0,
        funding_profile=FundingProfile.STANDARD, market_bear_fn=market_bear_fn,
    )
    for label, r_obj, wmode, strats in model_specs:
        res = _run_model(runner_cp, label, r_obj, weight_mode=wmode, shadow_rets=shadow_cp, enabled_strategies=strats)
        results["CONTINUOUS_PERP"][label] = res.to_summary_dict()
        _print_row(res, "CP")

    # 2. Secondary Matrix: STRICT_EQUITY_GAP
    print("\n================ 2. STRICT_EQUITY_GAP (2021-2026) ================", flush=True)
    runner_eg = PortfolioRunner(
        snap, feed, window, continuous_perp=False, cost_multiplier=1.0,
        funding_profile=FundingProfile.STANDARD, market_bear_fn=market_bear_fn,
    )
    for label, r_obj, wmode, strats in model_specs:
        res = _run_model(runner_eg, label, r_obj, weight_mode=wmode, shadow_rets=shadow_eg, enabled_strategies=strats)
        results["STRICT_EQUITY_GAP"][label] = res.to_summary_dict()
        _print_row(res, "EG")

    # 3. Stress Test A: 2x Cost (CONTINUOUS_PERP)
    print("\n================ 3. STRESS: 2x COST (CONTINUOUS_PERP) ================", flush=True)
    runner_2x = PortfolioRunner(
        snap, feed, window, continuous_perp=True, cost_multiplier=2.0,
        funding_profile=FundingProfile.STANDARD, market_bear_fn=market_bear_fn,
    )
    stress_2x_labels = {
        "B0_Single_RBOT", "B1_Static_Equal_3Strat", "B2_SlowDailyGate_3Strat", "B2_Gate_RBOT_AlwaysOn",
        "M1_2State_Eq", "M1_2State_IV", "M1_3State_Eq",
        "M2_1d_2State_Eq", "M2_1d_3State_Eq", "M2_4h_2State_Eq", "M2_4h_3State_Eq",
    }
    for label, r_obj, wmode, strats in model_specs:
        if label not in stress_2x_labels:
            continue
        res = _run_model(runner_2x, label, r_obj, weight_mode=wmode, shadow_rets=shadow_cp_2x, enabled_strategies=strats)
        results["STRESS_2X_COST"][label] = res.to_summary_dict()
        _print_row(res, "2X")

    # 4. Stress Test B: EXTREME_NEG_BEAR Funding (-0.05%/8h in bear)
    print("\n================ 4. STRESS: EXTREME_NEG_BEAR FUNDING ================", flush=True)
    runner_ext = PortfolioRunner(
        snap, feed, window, continuous_perp=True, cost_multiplier=1.0,
        funding_profile=FundingProfile.EXTREME_NEG_BEAR, market_bear_fn=market_bear_fn,
    )
    stress_ext_labels = {
        "B1_Static_Equal_3Strat", "B2_SlowDailyGate_3Strat", "B2_Gate_RBOT_AlwaysOn",
        "M1_2State_Eq", "M1_3State_Eq", "M2_1d_2State_Eq", "M2_1d_3State_Eq", "M2_4h_2State_Eq", "M2_4h_3State_Eq",
    }
    for label, r_obj, wmode, strats in model_specs:
        if label not in stress_ext_labels:
            continue
        res = _run_model(runner_ext, label, r_obj, weight_mode=wmode, shadow_rets=shadow_cp, enabled_strategies=strats)
        results["STRESS_EXTREME_NEG_BEAR"][label] = res.to_summary_dict()
        _print_row(res, "XF")

    # 5. Stress Test C: M1 Parameter +/-15% Perturbation
    print("\n================ 5. STRESS: M1 PARAMETER +/-15% PERTURBATION ================", flush=True)
    for delta, tag in ((-0.15, "minus15"), (0.15, "plus15")):
        cal_p = M1FrozenCalibration.fit_frozen(soxl_daily, perturb_pct=delta)
        z_ent = -2.5 * (1.0 + delta)
        z_ext = -1.0 * (1.0 + delta)
        for ns in (2, 3):
            r_p = CausalM1Router(
                soxl_daily, bars_4h, calibration=cal_p, n_states=ns, z4h_enter=z_ent, z4h_exit=z_ext
            )
            lbl = f"M1_{ns}State_Eq_{tag}"
            res = _run_model(runner_cp, lbl, r_p, weight_mode=WeightMode.ACTIVE_EQUAL)
            results["STRESS_M1_PERTURB"][lbl] = res.to_summary_dict()
            _print_row(res, "P15")

    # Collect M2 HMM period diagnostics (min(diag(A)), occupancy, switches)
    print("\n================ 6. M2 HMM PERIOD DIAGNOSTICS ================", flush=True)
    for lbl, r_obj in (
        ("M2_1d_2State_Eq", m2_1d_2s_hyst),
        ("M2_1d_2State_MAP", m2_1d_2s_map),
        ("M2_1d_3State_Eq", m2_1d_3s_hyst),
        ("M2_4h_2State_Eq", m2_4h_2s_hyst),
        ("M2_4h_3State_Eq", m2_4h_3s_hyst),
    ):
        diag = r_obj.get_period_diagnostics()
        cp_res = results["CONTINUOUS_PERP"][lbl]
        diag["regime_occupancy_pct"] = cp_res["regime_occupancy_pct"]
        diag["regime_switches"] = cp_res["regime_switches"]
        results["M2_DIAGNOSTICS"][lbl] = diag
        print(
            f"[M2] {lbl:18s} | periods={diag['periods_fitted']:2d} | "
            f"min_diag(A)={diag['overall_min_diag_A']} | fallbacks={diag['persistence_fallback_count']} | "
            f"Sw={diag['regime_switches']:3d} | occ={diag['regime_occupancy_pct']}",
            flush=True,
        )

    results, cmp_res = finalize_script_validation_run(
        results,
        script_name="run_v31_routing_experiment",
        symbol="SOXL/USDT:USDT",
        timeframe="4h",
        bars=bars_4h,
        funding_events=getattr(snap, "funding_events", None),
        fill_config=FillConfig.realistic(),
        source_paths=[Path(__file__)],
        repo_root=ROOT,
        baseline_path=args.baseline_json,
        strict_compare=args.strict_compare,
    )
    if cmp_res is not None:
        print(f"Baseline comparison verdict: {cmp_res.verdict} (comparable={cmp_res.comparable})", flush=True)
    out_path = args.output_json
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    elapsed = time.time() - t0
    print(f"\nCompleted full v3.1-v2 experiment matrix in {elapsed:.1f}s -> saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
