# -*- coding: utf-8 -*-
"""Phase 0 Baseline & DMRR Internal-Router Ablation Runner.

Evaluates on ``data/soxl_usdt_fut_snapshot.json`` across W1..W4 & W_LS:
1. DMRR Internal-Router Ablation: ``external_regime_override=False`` vs ``True``.
2. Single Strategies (RBOT, DMRR, BBSS) vs Phase 0 Static Ensembles:
   - Multi-Account Equal-Weight Static (1/3 RBOT + 1/3 DMRR + 1/3 BBSS)
   - Multi-Account Causal 14-Day Inverse-Volatility Static (strictly pre-window causal)
   - Multi-Account Fixed 50/25/25 Static (50% RBOT + 25% DMRR + 25% BBSS)
   - Single-Account Mutex Static (full 1.0x equity scale, priority BBSS > RBOT > DMRR)
   - Micro-Account 100 USDT Stress Simulation (Multi-Account & Single-Account)
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exbacktest.models import FillConfig, IntraBarPath, MarketFillTiming  # noqa: E402
from exbacktest.validation.runner import finalize_script_validation_run  # noqa: E402
from strategies.portfolio_replay import (  # noqa: E402
    PortfolioReplaySummary,
    StrategyAllocationSpec,
    compute_causal_inverse_vol_weights,
    run_multi_account_portfolio_replay,
    run_single_account_mutex_replay,
)
from strategies.soxl_data import (  # noqa: E402
    DEFAULT_SNAPSHOT_PATH,
    CausalMarketFeed,
    EvalWindow,
    SOXLSnapshot,
    compute_bh_return_pct,
    get_eval_windows,
    load_soxl_snapshot,
)

STRESS_FILL_CONFIG = FillConfig(
    intra_bar_path=IntraBarPath.PESSIMISTIC,
    market_fill_timing=MarketFillTiming.NEXT_OPEN,
    spread_bp=Decimal("2"),
    taker_slippage_bp=Decimal("3"),
)

WINDOW_ORDER: Tuple[str, ...] = ("W1", "W2", "W3", "W4", "W_LS")
MS_PER_DAY = 86_400_000
INV_VOL_LOOKBACK_DAYS = 14


def _fmt_summary(window_name: str, mode_tag: str, s: PortfolioReplaySummary) -> Dict[str, Any]:
    return {
        "window": window_name,
        "exec_mode": mode_tag,
        "label": s.label,
        "replay_mode": s.mode,
        "initial_equity": float(s.initial_equity),
        "final_equity": round(float(s.final_equity), 2),
        "return_pct": round(s.total_return_pct, 2),
        "max_dd_pct": round(s.max_drawdown_pct, 2),
        "calmar": round(s.calmar_ratio, 2),
        "pf": round(s.profit_factor, 2),
        "round_trips": s.total_round_trips,
        "liquidations": s.liquidation_count,
        "micro_concentrated": s.micro_concentrated,
        "mutex_blocked": s.mutex_blocked_entries,
        "per_strategy_trades": dict(s.per_strategy_trades),
        "effective_weights": {k: round(v, 4) for k, v in s.effective_weights.items()},
    }


def _compute_window_causal_inv_vol_allocations(
    *,
    snapshot: SOXLSnapshot,
    feed: CausalMarketFeed,
    window: EvalWindow,
    fill_config: Optional[FillConfig],
    pessimistic_sl_first: bool,
    lookback_days: int = INV_VOL_LOOKBACK_DAYS,
) -> List[StrategyAllocationSpec]:
    """Compute strictly zero-lookahead 14d inverse-volatility weights prior to ``window.eval_start_ts``."""
    cutoff_ts = window.eval_start_ts
    vol_start_ts = cutoff_ts - lookback_days * MS_PER_DAY
    pre_window = EvalWindow(
        name=f"{window.name}_pre14d",
        label="Strictly causal 14d pre-window for inverse-vol weighting",
        eval_start_ts=vol_start_ts,
        eval_end_decision_ts=cutoff_ts,
        warmup_start_ts=min(window.warmup_start_ts, vol_start_ts - 21 * MS_PER_DAY),
    )

    base_legs = [
        ("rbot", "Regime_Breakout_OI_Trend"),
        ("dmrr", "Dual_Mode_Regime_Router"),
        ("bbss", "Bear_BounceShort_30m"),
    ]
    returns_by_sid: Dict[str, List[float]] = {}
    for sid, sname in base_legs:
        res, _ = run_multi_account_portfolio_replay(
            snapshot=snapshot,
            feed=feed,
            window=pre_window,
            allocations=[StrategyAllocationSpec(sid, sname, Decimal("1"))],
            total_capital=Decimal("10000"),
            fill_config=fill_config,
            include_funding=True,
            pessimistic_sl_first=pessimistic_sl_first,
            label=f"pre14d_{sid}",
            enable_micro_concentration=False,
        )
        curve = res.combined_equity_curve
        # Hard zero-lookahead assertion: only use equity points strictly <= cutoff_ts
        pts = [pt for pt in curve if vol_start_ts <= pt.ts <= cutoff_ts]
        assert all(pt.ts <= cutoff_ts for pt in pts), "Lookahead detected in pre-window curve"
        rets: List[float] = []
        for prev_pt, cur_pt in zip(pts, pts[1:]):
            p_eq = float(prev_pt.equity)
            c_eq = float(cur_pt.equity)
            if p_eq > 0.0:
                rets.append((c_eq - p_eq) / p_eq)
        returns_by_sid[sid] = rets

    weights = compute_causal_inverse_vol_weights(returns_by_sid)
    return [
        StrategyAllocationSpec(sid, sname, weights[sid])
        for sid, sname in base_legs
    ]


def run_phase0_suite(
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    windows_to_run: Sequence[str] = WINDOW_ORDER,
) -> Dict[str, Any]:
    snapshot = load_soxl_snapshot(snapshot_path)
    feed = CausalMarketFeed.from_snapshot(snapshot)
    all_windows = get_eval_windows(snapshot)

    dmrr_ablation_rows: List[Dict[str, Any]] = []
    portfolio_rows: List[Dict[str, Any]] = []
    micro_rows: List[Dict[str, Any]] = []

    single_specs = [
        ("Single_RBOT", [StrategyAllocationSpec("rbot", "Regime_Breakout_OI_Trend", Decimal("1"))]),
        ("Single_DMRR", [StrategyAllocationSpec("dmrr", "Dual_Mode_Regime_Router", Decimal("1"))]),
        ("Single_BBSS", [StrategyAllocationSpec("bbss", "Bear_BounceShort_30m", Decimal("1"))]),
    ]
    equal_static = [
        StrategyAllocationSpec("rbot", "Regime_Breakout_OI_Trend", Decimal("0.3334")),
        StrategyAllocationSpec("dmrr", "Dual_Mode_Regime_Router", Decimal("0.3333")),
        StrategyAllocationSpec("bbss", "Bear_BounceShort_30m", Decimal("0.3333")),
    ]
    fixed_50_25_25 = [
        StrategyAllocationSpec("rbot", "Regime_Breakout_OI_Trend", Decimal("0.50")),
        StrategyAllocationSpec("dmrr", "Dual_Mode_Regime_Router", Decimal("0.25")),
        StrategyAllocationSpec("bbss", "Bear_BounceShort_30m", Decimal("0.25")),
    ]

    for wname in windows_to_run:
        win = all_windows[wname]
        _, eval_bars_4h = win.filter_bars(snapshot.bars_by_tf["4h"], "4h")
        bh_pct = float(compute_bh_return_pct(eval_bars_4h))

        for mode_tag, fcfg, sl_first in (
            ("standard", None, False),
            ("stress", STRESS_FILL_CONFIG, True),
        ):
            # 1. DMRR Internal-Router Ablation
            for ext_override, tag in ((False, "DMRR_InternalRouter_ON"), (True, "DMRR_InternalRouter_OFF")):
                _, summ = run_multi_account_portfolio_replay(
                    snapshot=snapshot,
                    feed=feed,
                    window=win,
                    allocations=[
                        StrategyAllocationSpec(
                            "dmrr",
                            "Dual_Mode_Regime_Router",
                            Decimal("1"),
                            strategy_kwargs={"external_regime_override": ext_override},
                        )
                    ],
                    total_capital=Decimal("10000"),
                    fill_config=fcfg,
                    include_funding=True,
                    pessimistic_sl_first=sl_first,
                    label=tag,
                    enable_micro_concentration=False,
                )
                row = _fmt_summary(wname, mode_tag, summ)
                row["bh_pct"] = round(bh_pct, 2)
                dmrr_ablation_rows.append(row)

            # 2. Strictly Causal 14d Inverse-Volatility Static Allocations (P1-3)
            causal_inv_vol_allocs = _compute_window_causal_inv_vol_allocations(
                snapshot=snapshot,
                feed=feed,
                window=win,
                fill_config=fcfg,
                pessimistic_sl_first=sl_first,
            )

            # 3. Singles + Multi-Account Static Ensembles (10,000 USDT)
            for label, allocs in (
                *single_specs,
                ("Static_Equal_MultiAcc", equal_static),
                ("Static_CausalInvVol14d_MultiAcc", causal_inv_vol_allocs),
                ("Static_Fixed50_25_25_MultiAcc", fixed_50_25_25),
            ):
                _, summ = run_multi_account_portfolio_replay(
                    snapshot=snapshot,
                    feed=feed,
                    window=win,
                    allocations=allocs,
                    total_capital=Decimal("10000"),
                    fill_config=fcfg,
                    include_funding=True,
                    pessimistic_sl_first=sl_first,
                    label=label,
                    enable_micro_concentration=False,
                )
                row = _fmt_summary(wname, mode_tag, summ)
                row["bh_pct"] = round(bh_pct, 2)
                portfolio_rows.append(row)

            # 4. Single-Account Mutex Static Ensemble (full 1.0x equity scale per P0-2)
            _, summ_mutex = run_single_account_mutex_replay(
                snapshot=snapshot,
                feed=feed,
                window=win,
                allocations=fixed_50_25_25,
                total_capital=Decimal("10000"),
                fill_config=fcfg,
                include_funding=True,
                pessimistic_sl_first=sl_first,
                label="Static_Fixed50_25_25_SingleMutex",
                enable_micro_concentration=False,
            )
            row_m = _fmt_summary(wname, mode_tag, summ_mutex)
            row_m["bh_pct"] = round(bh_pct, 2)
            portfolio_rows.append(row_m)

            # 5. 100 USDT Micro-Account Stress Simulation on W4 & W_LS
            if wname in ("W4", "W_LS") and mode_tag == "stress":
                for micro_label, micro_conc, runner_fn in (
                    ("Micro100_MultiAcc_Fixed50_25_25", False, run_multi_account_portfolio_replay),
                    ("Micro100_MultiAcc_AutoConcentrate", True, run_multi_account_portfolio_replay),
                    ("Micro100_SingleMutex_Full1x", False, run_single_account_mutex_replay),
                ):
                    _, s_micro = runner_fn(
                        snapshot=snapshot,
                        feed=feed,
                        window=win,
                        allocations=fixed_50_25_25,
                        total_capital=Decimal("100"),
                        fill_config=fcfg,
                        include_funding=True,
                        pessimistic_sl_first=sl_first,
                        label=micro_label,
                        enable_micro_concentration=micro_conc,
                    )
                    rm = _fmt_summary(wname, mode_tag, s_micro)
                    rm["bh_pct"] = round(bh_pct, 2)
                    micro_rows.append(rm)

    payload: Dict[str, Any] = {
        "dmrr_ablation": dmrr_ablation_rows,
        "portfolio_baselines": portfolio_rows,
        "micro_100_stress": micro_rows,
    }
    payload, _ = finalize_script_validation_run(
        payload,
        script_name="run_phase0_baseline",
        symbol="SOXL/USDT:USDT",
        timeframe="30m",
        bars=snapshot.bars_by_tf.get("30m"),
        funding_events=snapshot.funding_events,
        initial_equity=Decimal("10000"),
        leverage=Decimal("5"),
        fill_config=FillConfig.realistic(),
        source_paths=[Path(__file__)],
        repo_root=ROOT,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 baseline & DMRR ablation study.")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--strict-compare", action="store_true")
    args = parser.parse_args()

    res = run_phase0_suite()
    if args.baseline_json is not None:
        from exbacktest.validation.comparison import compare_validation_runs

        baseline_obj = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        cmp_res = compare_validation_runs(baseline_obj, res, strict=args.strict_compare)
        res["baseline_comparison"] = cmp_res.to_dict()
        print(f"Baseline comparison verdict: {cmp_res.verdict} (comparable={cmp_res.comparable})")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== 1. DMRR Internal-Router Ablation (Stress Mode) ===")
    for r in res["dmrr_ablation"]:
        if r["exec_mode"] == "stress":
            print(
                f"{r['window']:4s} | {r['label']:24s} | ret={r['return_pct']:+7.2f}% | "
                f"dd={r['max_dd_pct']:6.2f}% | calmar={r['calmar']:6.2f} | pf={r['pf']:5.2f} | "
                f"rt={r['round_trips']:3d} | liq={r['liquidations']}"
            )

    print("\n=== 2. Singles vs Phase 0 Static Ensembles (Stress Mode, 10,000 USDT) ===")
    for r in res["portfolio_baselines"]:
        if r["exec_mode"] == "stress":
            print(
                f"{r['window']:4s} | {r['label']:34s} | ret={r['return_pct']:+7.2f}% | "
                f"dd={r['max_dd_pct']:6.2f}% | calmar={r['calmar']:6.2f} | pf={r['pf']:5.2f} | "
                f"rt={r['round_trips']:3d} | liq={r['liquidations']} | w={r['effective_weights']}"
            )

    print("\n=== 3. 100 USDT Micro-Account Stress Simulation (W4 & W_LS) ===")
    for r in res["micro_100_stress"]:
        print(
            f"{r['window']:4s} | {r['label']:36s} | ret={r['return_pct']:+7.2f}% | "
            f"dd={r['max_dd_pct']:6.2f}% | pf={r['pf']:5.2f} | rt={r['round_trips']:3d} | "
            f"conc={r['micro_concentrated']} | liq={r['liquidations']}"
        )


if __name__ == "__main__":
    main()
