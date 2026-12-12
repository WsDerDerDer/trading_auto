# -*- coding: utf-8 -*-
"""v3.2 Dynamic Leverage & Small-Cap 2021-2026 6-Year OOS Validation Runner.

Strictly uses Step 1 frozen priors (zero parameter tuning or hindsight fitting)
to compare M2_1d_2State_Eq + RBOT_ALWAYS_ON (50/50) across:
  - M2_1d_2State_Eq_BaselineLev (10,000 USDT, native leverage)
  - M2_1d_2State_Eq_DynLev_10k  (10,000 USDT, v3.2 dynamic leverage)
  - M2_1d_2State_Eq_DynLev_1k   ( 1,000 USDT, v3.2 small-cap dynamic leverage)
  - M2_1d_2State_Eq_DynLev_500  (   500 USDT, v3.2 micro-cap dynamic leverage)

Scenarios:
  1. CONTINUOUS_PERP (1x cost, STANDARD funding)
  2. STRICT_EQUITY_GAP (1x cost, STANDARD funding, NEXT_OPEN + raw gap open)
  3. STRESS_2X_COST (CONTINUOUS_PERP, 2x cost)
  4. STRESS_EXTREME_NEG_BEAR (CONTINUOUS_PERP, -0.05%/8h bear funding)

Outputs structured JSON with yearly 2021-2026 breakdown to:
  /tmp/v32_dynamic_leverage_results.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exbacktest.models import FillConfig  # noqa: E402
from exbacktest.validation.runner import finalize_script_validation_run  # noqa: E402
from execution.portfolio_runner import PortfolioRunner, PortfolioRunResult  # noqa: E402
from routing.dynamic_leverage import DynamicLeverageConfig, DynamicLeverageController  # noqa: E402
from routing.m2_causal_hmm import CausalExpandingHMMRouter  # noqa: E402
from routing.types import ALL_STRATEGY_IDS, FundingProfile, WeightMode  # noqa: E402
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


def _print_row(res: PortfolioRunResult, tag: str) -> None:
    d = res.to_summary_dict()
    dyn = d.get("dynamic_leverage_stats") or {}
    mult_s = f"{dyn['avg_leverage_multiplier']:.3f}" if "avg_leverage_multiplier" in dyn else "  -  "
    ent_gl_s = f"{dyn['entry_gross_leverage_max']:.2f}x" if "entry_gross_leverage_max" in dyn else "  -  "
    mtm_gl_s = f"{dyn['mtm_gross_leverage_max']:.2f}x" if "mtm_gross_leverage_max" in dyn else "  -  "
    sh_s = str(dyn.get("soft_halt_ticks", "-"))
    print(
        f"[{tag:4s}] {d['label']:28s} | eq0={d['initial_equity']:8.0f} -> {d['final_equity']:10.2f} | "
        f"ret={d['total_return_pct']:+8.2f}% | CAGR={d['cagr_pct']:+6.2f}% | "
        f"DD={d['max_drawdown_pct']:6.2f}% | Calmar={d['calmar_ratio']:6.3f} | "
        f"Sharpe={d['sharpe_ratio']:5.2f} | PF={d['profit_factor']:5.2f} | "
        f"RT={d['total_round_trips']:4d} | Liq={d['liquidation_count']} | "
        f"avgM={mult_s} | entGL={ent_gl_s} | mtmGL={mtm_gl_s} | SH={sh_s}",
        flush=True,
    )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run v3.2 dynamic leverage validation.")
    parser.add_argument("out_path", nargs="?", type=Path, default=Path("/tmp/v32_dynamic_leverage_results_v2.json"))
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--strict-compare", action="store_true")
    args = parser.parse_args(argv)
    t0 = time.time()
    print("Loading TwelveData 6-year SOXL snapshot...", flush=True)
    snap, daily_map = load_twelvedata_multiyear(DEFAULT_TWELVEDATA_JSON)
    feed = CausalMarketFeed.from_snapshot(snap)
    window = _build_full_6y_window()
    soxl_daily = daily_map["SOXL"]

    macro_gate = MacroRegimeGate(
        soxx_daily=daily_map["SOXX"],
        soxl_daily=soxl_daily,
        qqq_daily=daily_map["QQQ"],
        spy_daily=daily_map["SPY"],
        config=MacroGateConfig(),
    )

    def market_bear_fn(ts: int) -> bool:
        return macro_gate.evaluate(ts).regime == MacroRegime.BEAR

    hmm_router = CausalExpandingHMMRouter(
        timeframe="1d",
        daily_bars=soxl_daily,
        n_states=2,
        use_hysteresis=True,
        oos_start_ts=window.eval_start_ts,
    )
    lev_cfg = DynamicLeverageConfig()

    # (label, initial_cash, use_dynamic_leverage)
    variants: List[Tuple[str, float, bool]] = [
        ("M2_1d_2State_Eq_BaselineLev", 10_000.0, False),
        ("M2_1d_2State_Eq_DynLev_10k", 10_000.0, True),
        ("M2_1d_2State_Eq_DynLev_1k", 1_000.0, True),
        ("M2_1d_2State_Eq_DynLev_500", 500.0, True),
    ]

    scenarios: List[Tuple[str, str, bool, float, FundingProfile]] = [
        ("CONTINUOUS_PERP", "CP", True, 1.0, FundingProfile.STANDARD),
        ("STRICT_EQUITY_GAP", "EG", False, 1.0, FundingProfile.STANDARD),
        ("STRESS_2X_COST", "2X", True, 2.0, FundingProfile.STANDARD),
        ("STRESS_EXTREME_NEG_BEAR", "XF", True, 1.0, FundingProfile.EXTREME_NEG_BEAR),
    ]

    results: Dict[str, Any] = {
        "metadata": {
            "version": "v3.2",
            "routing_model": "M2_1d_2State_Eq",
            "routing_mapping": "RBOT_ALWAYS_ON",
            "frozen_dynamic_leverage_config": asdict(lev_cfg),
            "window": window.to_dict(),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    }

    for sc_name, sc_tag, is_cp, cost_mult, fund_prof in scenarios:
        print(f"\n================ {sc_name} ================", flush=True)
        results[sc_name] = {}
        for label, init_cash, use_dyn in variants:
            hmm_router.reset()
            allocator = WeightAllocator(WeightMode.ACTIVE_EQUAL)
            lev_ctrl: Optional[DynamicLeverageController] = (
                DynamicLeverageController(
                    soxl_daily,
                    config=lev_cfg,
                    initial_peak_equity=init_cash,
                )
                if use_dyn
                else None
            )
            runner = PortfolioRunner(
                snap,
                feed,
                window,
                initial_cash=init_cash,
                continuous_perp=is_cp,
                cost_multiplier=cost_mult,
                funding_profile=fund_prof,
                market_bear_fn=market_bear_fn,
            )
            res = runner.run(
                router_fn=hmm_router.evaluate,
                weight_allocator=allocator,
                enabled_strategies=ALL_STRATEGY_IDS,
                label=label,
                leverage_controller=lev_ctrl,
            )
            results[sc_name][label] = res.to_summary_dict()
            _print_row(res, sc_tag)

    results["M2_DIAGNOSTICS"] = hmm_router.get_period_diagnostics()

    results, cmp_res = finalize_script_validation_run(
        results,
        script_name="run_v32_dynamic_leverage_validation",
        symbol="SOXL/USDT:USDT",
        timeframe="4h",
        bars=snap.bars_by_tf.get("4h"),
        funding_events=getattr(snap, "funding_events", None),
        fill_config=FillConfig.realistic(),
        source_paths=[Path(__file__)],
        repo_root=ROOT,
        baseline_path=args.baseline_json,
        strict_compare=args.strict_compare,
    )
    if cmp_res is not None:
        print(f"Baseline comparison verdict: {cmp_res.verdict} (comparable={cmp_res.comparable})", flush=True)
    out_path = args.out_path
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    elapsed = time.time() - t0
    print(f"\nCompleted v3.2 dynamic leverage validation in {elapsed:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
