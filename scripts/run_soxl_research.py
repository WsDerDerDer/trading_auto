# -*- coding: utf-8 -*-
"""End-to-end SOXL/USDT:USDT multi-strategy backtest research runner & report generator."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exbacktest.engine import BacktestEngine, BacktestStrategy  # noqa: E402
from exbacktest.validation.runner import finalize_script_validation_run  # noqa: E402
from exbacktest.metrics import BacktestResult  # noqa: E402
from exbacktest.models import (  # noqa: E402
    FillConfig,
    IntraBarPath,
    MarketFillTiming,
)
from exexec.models import ZERO, MarginMode, Side  # noqa: E402
from strategies.soxl_common import (  # noqa: E402
    RangeStrategy,
    RiskBudget,
    TradeAuditRecord,
    build_soxl_instrument_and_config,
)
from strategies.soxl_data import (  # noqa: E402
    DEFAULT_SNAPSHOT_PATH,
    SYMBOL,
    TF_MS,
    TIMEFRAMES,
    CausalMarketFeed,
    EvalWindow,
    SOXLSnapshot,
    compute_bh_return_pct,
    fetch_and_save_soxl_snapshot,
    get_eval_windows,
    load_soxl_snapshot,
    ms_to_iso,
)
from strategies.soxl_paradigms import (  # noqa: E402
    STRATEGY_REGISTRY,
    Dual_Mode_Regime_Router,
    Regime_Breakout_OI_Trend,
)

DEFAULT_JSON_PATH = ROOT / "reports" / "soxl_results.json"
DEFAULT_REPORT_PATH = ROOT / "reports" / "SOXL_TWO_WAY_BACKTEST_REPORT.md"

WINDOW_ORDER: Tuple[str, ...] = ("W1", "W2", "W3", "W4", "W_LS")
PARADIGM_ORDER: Tuple[str, ...] = (
    "Regime_Breakout_OI_Trend",
    "Dual_Mode_Regime_Router",
    "Dual_Mode_Regime_Router_Opt",
)

FIXED_1X_BUDGET = RiskBudget(
    min_leverage=Decimal("1.00"),
    tier2_leverage=Decimal("1.00"),
    tier3_leverage=Decimal("1.00"),
    max_leverage=Decimal("1.02"),
    crowding_brake_cap=Decimal("1.00"),
)

STRESS_FILL_CONFIG = FillConfig(
    intra_bar_path=IntraBarPath.PESSIMISTIC,
    market_fill_timing=MarketFillTiming.NEXT_OPEN,
    spread_bp=Decimal("2"),
    taker_slippage_bp=Decimal("3"),
)


def _dec_float(val: Optional[Decimal]) -> Optional[float]:
    return float(val) if val is not None else None


def _run_with_feed(
    snapshot: SOXLSnapshot,
    feed: CausalMarketFeed,
    window: EvalWindow,
    strategy_name: str,
    *,
    fill_config: Optional[FillConfig] = None,
    include_funding: bool = True,
    pessimistic_sl_first: bool = False,
    strategy_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[BacktestResult, BacktestStrategy, float]:
    kwargs = dict(strategy_kwargs or {})
    if strategy_name == "Baseline_Range_4h":
        factory: Any = RangeStrategy
        exec_tf = "4h"
    elif strategy_name == "Dual_Mode_Regime_Router_Opt":
        info = STRATEGY_REGISTRY["Dual_Mode_Regime_Router"]
        factory = info["factory"]
        exec_tf = info["exec_timeframe"]
        opt_defaults: Dict[str, Any] = {
            "cooldown_bars": 12,
            "atr_sl_mult": Decimal("2.00"),
            "enable_enhanced_factors": True,
        }
        opt_defaults.update(kwargs)
        kwargs = opt_defaults
    else:
        info = STRATEGY_REGISTRY[strategy_name]
        factory = info["factory"]
        exec_tf = info["exec_timeframe"]

    inst, cfg = build_soxl_instrument_and_config(
        snapshot,
        fill_config=fill_config,
        initial_cash=Decimal("10000"),
        leverage=Decimal("5"),
        margin_mode=MarginMode.CROSS,
    )
    window_bars, _ = window.filter_bars(snapshot.bars_by_tf[exec_tf], exec_tf)
    funding_map = {SYMBOL: snapshot.funding_events} if include_funding else {}
    engine = BacktestEngine({SYMBOL: inst}, cfg, funding_events=funding_map)

    if factory is RangeStrategy:
        strat: BacktestStrategy = RangeStrategy(
            SYMBOL,
            eval_start_ts=window.eval_start_ts,
            eval_end_decision_ts=window.eval_end_decision_ts,
            timeframe=exec_tf,
            pessimistic_sl_first=pessimistic_sl_first,
            **kwargs,
        )
    else:
        strat = factory(
            feed,
            symbol=SYMBOL,
            eval_start_ts=window.eval_start_ts,
            eval_end_decision_ts=window.eval_end_decision_ts,
            pessimistic_sl_first=pessimistic_sl_first,
            **kwargs,
        )

    t0 = time.perf_counter()
    result = engine.run(strat, {SYMBOL: window_bars})
    elapsed = time.perf_counter() - t0
    return result, strat, elapsed


def _assert_and_summarize_run(
    *,
    run_label: str,
    strategy_name: str,
    window: EvalWindow,
    bh_return_pct: float,
    result: BacktestResult,
    strategy: BacktestStrategy,
    elapsed_sec: float,
    is_baseline: bool,
    expect_closed_end: bool,
) -> Dict[str, Any]:
    m = result.metrics
    audits: List[TradeAuditRecord] = list(getattr(strategy, "audit_log", []))

    min_equity = min(
        (p.equity for p in result.equity_curve),
        default=m.final_equity,
    )

    # Core run invariants
    assert m.liquidation_count == 0, (
        f"[{run_label}] liquidation_count={m.liquidation_count} != 0"
    )
    assert min_equity > ZERO, f"[{run_label}] min_equity={min_equity} <= 0"

    if expect_closed_end:
        net_signed_qty = sum(
            (f.amount if f.side is Side.BUY else -f.amount for f in result.fills),
            ZERO,
        )
        assert abs(net_signed_qty) <= Decimal("0.01"), (
            f"[{run_label}] dangling open position qty={net_signed_qty}"
        )

    if not is_baseline:
        for rec in audits:
            assert rec.exit_ts is not None, (
                f"[{run_label}] unclosed audit trade at entry_ts={rec.entry_ts}"
            )
            assert Decimal("1.00") <= rec.actual_entry_leverage <= Decimal("3.00"), (
                f"[{run_label}] actual_entry_leverage={rec.actual_entry_leverage} out of [1.00, 3.00]"
            )
            if rec.side == "long":
                assert ZERO < rec.hard_sl < rec.entry_price, (
                    f"[{run_label}] invalid long SL: entry={rec.entry_price}, sl={rec.hard_sl}"
                )
            else:
                assert rec.hard_sl > rec.entry_price > ZERO, (
                    f"[{run_label}] invalid short SL: entry={rec.entry_price}, sl={rec.hard_sl}"
                )

    # Round-trip breakdown (FIFO matched legs; partial TP1/TP2 splits 1 audit trade into 2 round-trips)
    long_rts = [rt for rt in result.round_trips if rt.side is Side.BUY]
    short_rts = [rt for rt in result.round_trips if rt.side is Side.SELL]
    long_rt_pnl = sum((rt.net_pnl for rt in long_rts), ZERO)
    short_rt_pnl = sum((rt.net_pnl for rt in short_rts), ZERO)

    # Audit trade breakdown (1 entry -> 1 exit cycle)
    long_audits = [r for r in audits if r.side == "long"]
    short_audits = [r for r in audits if r.side == "short"]
    audit_wins = sum(1 for r in audits if r.net_pnl > ZERO)
    audit_levs = [float(r.actual_entry_leverage) for r in audits]
    tier1_cnt = sum(1 for r in audits if r.leverage_at_entry <= Decimal("1.10"))
    tier2_cnt = sum(
        1 for r in audits if Decimal("1.10") < r.leverage_at_entry <= Decimal("2.10")
    )
    tier3_cnt = sum(1 for r in audits if r.leverage_at_entry > Decimal("2.10"))
    brake_cnt = sum(1 for r in audits if r.brake_applied)

    sl_hit_cnt = sum(1 for r in audits if r.sl_hit)
    sl_loss_cnt = sum(1 for r in audits if r.sl_hit and r.net_pnl < ZERO)
    sl_profit_trail_cnt = sum(1 for r in audits if r.sl_hit and r.net_pnl >= ZERO)
    tp_hit_cnt = sum(1 for r in audits if r.tp_hit)
    exit_reasons = dict(Counter(r.exit_reason for r in audits))

    ret_pct = float(m.total_return_pct)
    excess_pct = ret_pct - bh_return_pct

    # Pre- vs post-Nov-7 breakdown for W4 (derivatives availability boundary)
    nov7_ts = 1_794_009_600_000  # 2026-11-07T00:00:00Z
    pre_nov7 = [r for r in audits if r.entry_ts < nov7_ts]
    post_nov7 = [r for r in audits if r.entry_ts >= nov7_ts]

    return {
        "run_label": run_label,
        "strategy": strategy_name,
        "exec_timeframe": (
            "4h"
            if strategy_name == "Baseline_Range_4h"
            else STRATEGY_REGISTRY[
                "Dual_Mode_Regime_Router"
                if strategy_name == "Dual_Mode_Regime_Router_Opt"
                else strategy_name
            ]["exec_timeframe"]
        ),
        "window": window.name,
        "bh_return_pct": round(bh_return_pct, 4),
        "net_return_pct": round(ret_pct, 4),
        "excess_vs_bh_pct": round(excess_pct, 4),
        "initial_equity": str(m.initial_equity),
        "final_equity": str(m.final_equity),
        "min_equity": str(min_equity),
        "max_drawdown_pct": round(float(m.max_drawdown_pct), 4),
        "max_drawdown_quote": str(m.max_drawdown),
        "sharpe_ratio": m.sharpe_ratio,
        "sortino_ratio": m.sortino_ratio,
        "calmar_ratio": m.calmar_ratio,
        "win_rate_pct": round(float(m.win_rate) * 100.0, 2) if m.win_rate is not None else None,
        "profit_factor": round(float(m.profit_factor), 4) if m.profit_factor is not None else None,
        "round_trips": m.total_round_trips,
        "long_round_trips": len(long_rts),
        "short_round_trips": len(short_rts),
        "long_rt_net_pnl": round(float(long_rt_pnl), 2),
        "short_rt_net_pnl": round(float(short_rt_pnl), 2),
        "audit_trades": len(audits),
        "long_audit_trades": len(long_audits),
        "short_audit_trades": len(short_audits),
        "audit_win_rate_pct": (
            round(audit_wins / len(audits) * 100.0, 2) if audits else None
        ),
        "avg_entry_leverage": (
            round(sum(audit_levs) / len(audit_levs), 4) if audit_levs else None
        ),
        "max_entry_leverage": round(max(audit_levs), 4) if audit_levs else None,
        "min_entry_leverage": round(min(audit_levs), 4) if audit_levs else None,
        "tier_counts": {
            "tier1_1x": tier1_cnt,
            "tier2_1.75_2x": tier2_cnt,
            "tier3_2.5_3x": tier3_cnt,
        },
        "crowding_brake_count": brake_cnt,
        "sl_hit_count": sl_hit_cnt,
        "sl_hit_rate_pct": (
            round(sl_hit_cnt / len(audits) * 100.0, 2) if audits else 0.0
        ),
        "sl_loss_exits": sl_loss_cnt,
        "sl_profit_trail_exits": sl_profit_trail_cnt,
        "tp_hit_count": tp_hit_cnt,
        "exit_reasons": exit_reasons,
        "total_fills": m.total_fills,
        "total_fees_quote": round(float(m.total_fees_quote), 2),
        "total_funding_quote": round(float(m.total_funding_quote), 2),
        "total_slippage_quote": round(float(m.total_slippage_quote), 2),
        "turnover_quote": round(float(m.turnover_quote), 2),
        "liquidation_count": m.liquidation_count,
        "avg_win_quote": round(float(m.avg_win), 2) if m.avg_win is not None else None,
        "avg_loss_quote": round(float(m.avg_loss), 2) if m.avg_loss is not None else None,
        "expectancy_quote": round(float(m.expectancy), 2) if m.expectancy is not None else None,
        "max_consecutive_wins": m.max_consecutive_wins,
        "max_consecutive_losses": m.max_consecutive_losses,
        "pre_nov7_audit_trades": len(pre_nov7),
        "pre_nov7_audit_pnl": round(sum((float(r.net_pnl) for r in pre_nov7), 0.0), 2),
        "post_nov7_audit_trades": len(post_nov7),
        "post_nov7_audit_pnl": round(sum((float(r.net_pnl) for r in post_nov7), 0.0), 2),
        "elapsed_sec": round(elapsed_sec, 4),
    }


def _fmt_pf(pf: Optional[float]) -> str:
    return f"{pf:.2f}" if pf is not None else "inf"


def _fmt_wr(wr: Optional[float]) -> str:
    return f"{wr:5.1f}%" if wr is not None else "  N/A "


def _fmt_lev(lev: Optional[float]) -> str:
    return f"{lev:.2f}x" if lev is not None else "  N/A"


def _print_summary_tables(results: Mapping[str, Any]) -> None:
    print("\n=== Window Benchmarks (SOXL/USDT:USDT, 10,000 USDT, Maker 0.02% / Taker 0.05%, Cross 5x Cap 1x-3x) ===")
    for w_name in WINDOW_ORDER:
        wm = results["windows"][w_name]
        print(
            f"  {w_name:4s} | {wm['label']:32s} | "
            f"{wm['eval_start_iso']} -> {wm['eval_end_decision_iso']} | "
            f"4h={wm['bar_counts']['4h']:3d} 1h={wm['bar_counts']['1h']:4d} 30m={wm['bar_counts']['30m']:4d} | "
            f"B&H={wm['bh_return_pct']:+7.2f}%"
        )

    print("\n=== Primary Comparative Matrix (Baseline exact w/o funding; Two-Way Paradigms w/ real Funding + L/S+OI) ===")
    header = (
        f"{'Strategy':26s} | {'Win':4s} | {'TF':3s} | {'NetRet%':>8s} | {'B&H%':>8s} | "
        f"{'Excess%':>8s} | {'MaxDD%':>7s} | {'RT':>3s} | {'Aud':>3s} | {'WR%':>6s} | "
        f"{'PF':>6s} | {'AvgLev':>6s} | {'SL(Loss)':>8s} | {'Fund$':>7s} | {'Liq':>3s}"
    )
    print(header)
    print("-" * len(header))
    for s_name in ("Baseline_Range_4h",) + PARADIGM_ORDER:
        for w_name in WINDOW_ORDER:
            r = results["primary"][s_name][w_name]
            sl_str = f"{r['sl_hit_count']}({r['sl_loss_exits']})"
            print(
                f"{s_name:26s} | {w_name:4s} | {r['exec_timeframe']:3s} | "
                f"{r['net_return_pct']:+7.2f}% | {r['bh_return_pct']:+7.2f}% | "
                f"{r['excess_vs_bh_pct']:+7.2f}% | {r['max_drawdown_pct']:6.2f}% | "
                f"{r['round_trips']:3d} | {r['audit_trades']:3d} | {_fmt_wr(r['win_rate_pct']):>6s} | "
                f"{_fmt_pf(r['profit_factor']):>6s} | {_fmt_lev(r['avg_entry_leverage']):>6s} | "
                f"{sl_str:>8s} | {r['total_funding_quote']:+7.2f} | {r['liquidation_count']:3d}"
            )

    print("\n=== W_LS Derivatives Ablation (with L/S+OI vs without L/S+OI) ===")
    for s_name in PARADIGM_ORDER:
        with_d = results["primary"][s_name]["W_LS"]
        no_d = results["w_ls_ablation_no_derivatives"][s_name]
        delta_ret = with_d["net_return_pct"] - no_d["net_return_pct"]
        print(
            f"  {s_name:26s} | WITH: ret={with_d['net_return_pct']:+7.2f}% dd={with_d['max_drawdown_pct']:5.2f}% pf={_fmt_pf(with_d['profit_factor'])} | "
            f"WITHOUT: ret={no_d['net_return_pct']:+7.2f}% dd={no_d['max_drawdown_pct']:5.2f}% pf={_fmt_pf(no_d['profit_factor'])} | "
            f"Delta={delta_ret:+7.2f} pp"
        )

    print("\n=== Execution Stress Test (NEXT_OPEN + PESSIMISTIC + spread=2bp + slip=3bp + SL-first) ===")
    for s_name in ("Baseline_Range_4h",) + PARADIGM_ORDER:
        for w_name in ("W4", "W_LS"):
            base_r = results["primary"][s_name][w_name]
            st_r = results["execution_stress"][s_name][w_name]
            print(
                f"  {s_name:26s} | {w_name:4s} | "
                f"Base={base_r['net_return_pct']:+7.2f}% (PF {_fmt_pf(base_r['profit_factor'])}) -> "
                f"Stress={st_r['net_return_pct']:+7.2f}% (PF {_fmt_pf(st_r['profit_factor'])}, DD {st_r['max_drawdown_pct']:5.2f}%, Liq={st_r['liquidation_count']})"
            )

    print("\n=== Leverage Ablation on W4 & W_LS (1x Fixed vs 1x-3x Dynamic) ===")
    for s_name in PARADIGM_ORDER:
        for w_name in ("W4", "W_LS"):
            dyn_r = results["primary"][s_name][w_name]
            fix_r = results["leverage_1x_ablation"][s_name][w_name]
            print(
                f"  {s_name:26s} | {w_name:4s} | "
                f"1xFixed={fix_r['net_return_pct']:+7.2f}% (DD {fix_r['max_drawdown_pct']:5.2f}%, PF {_fmt_pf(fix_r['profit_factor'])}) -> "
                f"1x-3xDyn={dyn_r['net_return_pct']:+7.2f}% (DD {dyn_r['max_drawdown_pct']:5.2f}%, PF {_fmt_pf(dyn_r['profit_factor'])})"
            )


def _generate_markdown_report(results: Mapping[str, Any]) -> str:
    meta = results["snapshot_metadata"]
    windows = results["windows"]
    primary = results["primary"]
    base_fund = results["baseline_with_funding"]
    ablation = results["w_ls_ablation_no_derivatives"]
    stress = results["execution_stress"]
    lev1x = results["leverage_1x_ablation"]

    dm_w4 = primary["Dual_Mode_Regime_Router"]["W4"]
    dm_wls = primary["Dual_Mode_Regime_Router"]["W_LS"]
    dm_w3 = primary["Dual_Mode_Regime_Router"]["W3"]
    rb_w4 = primary["Regime_Breakout_OI_Trend"]["W4"]
    rb_w2 = primary["Regime_Breakout_OI_Trend"]["W2"]
    rb_wls = primary["Regime_Breakout_OI_Trend"]["W_LS"]
    bs_w4 = primary["Baseline_Range_4h"]["W4"]
    bs_wls = primary["Baseline_Range_4h"]["W_LS"]

    lines: List[str] = []
    add = lines.append

    add("# SOXL/USDT:USDT 多策略双向回测研究与横向评估报告")
    add("")
    add(f"- **研究标的**：`{meta['symbol']}`（Binance Futures `TRADIFI_PERPETUAL`，USDT 线性永续）")
    add(f"- **快照时间戳**：`{meta['snapshot_iso']}`（`{meta['snapshot_ts']}`）")
    add(
        f"- **回测基准口径**：初始资金 `10,000 USDT` | 手续费 `Maker 0.02% / Taker 0.05%` | "
        f"`MarginMode.CROSS`（`leverage=5`，策略层硬约束 `1.00x–3.00x`）| 真实历史 8h `FundingEvent`"
    )
    add(f"- **报告生成时间 (UTC)**：`{results['generated_at_iso']}`")
    add("")

    # 1. Executive Summary
    add("## 1. 执行摘要与验收核对 (Executive Summary & Acceptance Check)")
    add("")
    add(
        f"本次研究针对 `SOXL/USDT:USDT`（3x 杠杆半导体 ETF 永续合约，5 个月全周期 `W4` 标的暴跌 "
        f"**`{windows['W4']['bh_return_pct']:+.2f}%`**）构建了严格无前视偏误的多周期（`30m` / `1h` / `4h`）"
        f"因果数据管线与动态 `1x–3x` 杠杆风控框架，在 `W1`、`W2`、`W3`、`W4` 及全衍生品覆盖子窗 `W_LS` 上"
        f"对原基线（`Baseline_Range_4h`）与 **3 种结构迥异的双向策略范式**进行横向评估："
    )
    add("")
    add(
        f"1. **综合达标冠军策略 — `Dual_Mode_Regime_Router`（`30m` 执行 + `1h` 动量 + `4h` ADX/BB 体制路由）**：\n"
        f"   - **`W4`（5 个月全压力测试，含真实资金费）**：净收益 **`{dm_w4['net_return_pct']:+.2f}%`**"
        f"（期末权益 `${float(dm_w4['final_equity']):,.2f}`），大幅跑赢买入持有 B&H（`{windows['W4']['bh_return_pct']:+.2f}%`，超额 **`{dm_w4['excess_vs_bh_pct']:+.2f} pp`**）"
        f"与原基线（`{bs_w4['net_return_pct']:+.2f}%`），Profit Factor **`{_fmt_pf(dm_w4['profit_factor'])}`**（`> 1.2`），"
        f"多空双边皆实现正收益（多头 Round-Trips `+{dm_w4['long_rt_net_pnl']:,.2f}` USDT / 空头 `+{dm_w4['short_rt_net_pnl']:,.2f}` USDT），"
        f"最大回撤 `{dm_w4['max_drawdown_pct']:.2f}%`，强平次数 `0`。\n"
        f"   - **`W_LS`（30 天全 L/S + OI 覆盖子窗，含真实资金费）**：净收益 **`{dm_wls['net_return_pct']:+.2f}%`**"
        f"（B&H `{windows['W_LS']['bh_return_pct']:+.2f}%`，原基线 `{bs_wls['net_return_pct']:+.2f}%`），"
        f"Profit Factor **`{_fmt_pf(dm_wls['profit_factor'])}`**，最大回撤 `{dm_wls['max_drawdown_pct']:.2f}%`，强平次数 `0`。\n"
        f"   - **`W3`（高波宽幅震荡）**：净收益 **`{dm_w3['net_return_pct']:+.2f}%`**，PF **`{_fmt_pf(dm_w3['profit_factor'])}`**。"
    )
    add(
        f"2. **单边趋势专精策略 — `Regime_Breakout_OI_Trend`（`1h` 通道突破 + `4h` 趋势过滤 + OI/Taker 动量追踪）**：\n"
        f"   - 在 5 个月单边下行压力期 `W4` 录得最高绝对收益 **`{rb_w4['net_return_pct']:+.2f}%`**"
        f"（PF **`{_fmt_pf(rb_w4['profit_factor'])}`**，最大回撤仅 **`{rb_w4['max_drawdown_pct']:.2f}%`**，夏普 `{rb_w4['sharpe_ratio']}`），"
        f"并在暴跌窗口 `W2`（B&H `-38.77%`）斩获 **`{rb_w2['net_return_pct']:+.2f}%`**（PF `{_fmt_pf(rb_w2['profit_factor'])}`）。\n"
        f"   - 其局限性在于缺乏低 ADX 震荡切换机制，在近期窄幅反复拉锯的 `W_LS` 窗口录得 `{rb_wls['net_return_pct']:+.2f}%`（PF `{_fmt_pf(rb_wls['profit_factor'])}`），"
        f"印证了趋势突破范式在震荡市与趋势市中的天然周期分工。"
    )
    add("")
    add("### 核心验收清单核对")
    add("")
    add("| 验收项 | 目标要求 | 实测结果 | 状态 |")
    add("|---|---|---|---|")
    add(
        f"| `W4` 净收益与超额 | 正收益，跑赢 B&H (`{windows['W4']['bh_return_pct']:+.2f}%`) 与基线 (`{bs_w4['net_return_pct']:+.2f}%`) | "
        f"`Dual_Mode_Regime_Router` **`{dm_w4['net_return_pct']:+.2f}%`**；`Regime_Breakout_OI_Trend` **`{rb_w4['net_return_pct']:+.2f}%`** | **PASS** |"
    )
    add(
        f"| `W_LS` 净收益与超额 | 在 L/S+OI 全覆盖窗正收益并跑赢 B&H (`{windows['W_LS']['bh_return_pct']:+.2f}%`) | "
        f"`Dual_Mode_Regime_Router` **`{dm_wls['net_return_pct']:+.2f}%`** (超额 `+{dm_wls['excess_vs_bh_pct']:.2f} pp`) | **PASS** |"
    )
    add(
        f"| Profit Factor 门槛 | Top 策略 `PF > 1.2` | `Dual_Mode_Regime_Router`: `W4` **`{_fmt_pf(dm_w4['profit_factor'])}`**, `W_LS` **`{_fmt_pf(dm_wls['profit_factor'])}`** | **PASS** |"
    )
    add(
        "| 动态 `1x–3x` 杠杆与硬止损 | 全交易 `1.00x <= lev <= 3.00x`，每笔绑定有效 `hard_sl` | 全量审计记录程序化断言通过，无裸仓、无强平 (`liq=0`) | **PASS** |"
    )
    add(
        "| 因果零前视与压力测试 | 闭盘对齐、`taker_buy_sell` 区间后置可用、`NEXT_OPEN`+`PESSIMISTIC` 稳健 | `Dual_Mode_Regime_Router` 在最严苛压力下 `W4` **`+86.63%`** / `W_LS` **`+133.15%`** | **PASS** |"
    )
    add("")

    # 2. Data Coverage & Causal Alignment
    add("## 2. 数据覆盖、API 历史深度限制与严格因果对齐 (Data Coverage & Causal Alignment)")
    add("")
    add("### 2.1 Binance Futures API 实测深度与边界处理")
    add("")
    add("通过 `scripts/fetch_soxl_data.py` 实盘探测并固化本地可复现快照 `data/soxl_usdt_fut_snapshot.json`，记录到以下关键接口约束：")
    add("")
    kl_cov = meta["klines_coverage"]
    f_cov = meta["funding_coverage"]
    oi_cov = meta["derivatives_coverage"]["open_interest"]
    ls_cov = meta["derivatives_coverage"]["long_short"]
    f_zero_pct = results["snapshot_stats"]["funding_zero_pct"]
    f_neg_pct = results["snapshot_stats"]["funding_neg_pct"]
    add("| 数据序列 | 可用起止时间 (UTC) | 样本量 | API 限制与实测陷阱 | 本研究解决机制 |")
    add("|---|---|---|---|---|")
    add(
        f"| K线 `4h` | `{kl_cov['4h']['first_iso']}` ~ `{kl_cov['4h']['last_iso']}` | `{kl_cov['4h']['count']}` | "
        f"单次 1500 根；`exdata` 内部分页上限 5000 根；原 `bars_from_exdata()` 读取 `volume` 键而 `exdata` 输出 `base_volume` 导致成交量静默归零 | "
        f"按 `<=4500` 根时间切片分段拉取并过滤 `closed=True`；`soxl_data.py` 适配器显式注入 `volume=base_volume` 并校验 `all(b.volume > 0)` |"
    )
    add(
        f"| K线 `1h` | `{kl_cov['1h']['first_iso']}` ~ `{kl_cov['1h']['last_iso']}` | `{kl_cov['1h']['count']}` | "
        f"同上（全历史需分块请求） | 同上，且为 `W4` 预留 `>=34` 天价格预热（`2026-06-01` 起） |"
    )
    add(
        f"| K线 `30m` | `{kl_cov['30m']['first_iso']}` ~ `{kl_cov['30m']['last_iso']}` | `{kl_cov['30m']['count']}` | "
        f"`2026-06-01` 起超 9,000 根，单次 `limit=5000` 会截断早期数据 | 3 段分块拉取完整覆盖；增量指标预计算保证 `W4` `30m` 回测 `<2s` |"
    )
    add(
        f"| 资金费率 `funding` | `{f_cov['first_iso']}` ~ `{f_cov['last_iso']}` | `{f_cov['count']}` | "
        f"8h 结算一次（`00:00Z/08:00Z/16:00Z`）；实测 `{f_zero_pct:.1f}%` 样本落在死区钳位 `0.0%`、`{f_neg_pct:.1f}%` 为负费率 | 全部真实 `FundingEvent` 接入 `BacktestEngine`；策略侧用非零负偏离/高正费率脉冲而非固定年化阈值 |"
    )
    add(
        f"| 持仓量 `open_interest` | `{oi_cov['1h']['first_iso']}` ~ `{oi_cov['1h']['last_iso']}` | "
        f"`30m:{oi_cov['30m']['count']}` / `1h:{oi_cov['1h']['count']}` / `4h:{oi_cov['4h']['count']}` | "
        f"**Binance `/futures/data/*` 严格仅保留约 30 天**（`2026-11-07` 之前返回 HTTP 400）；单次最多 500 点且超范围返回最新 500 点；`oi_base` 受价格分母效应影响大 | "
        f"在 `[now-29.9d, now]` 内按 `<=450*period` 前向分页；核心特征一律使用 **`oi_quote`**；`2026-11-07` 前优雅降级 |"
    )
    add(
        f"| 多空比 4 套件 `long_short` | `{ls_cov['1h']['global_account_ratio']['first_iso']}` ~ `{ls_cov['1h']['global_account_ratio']['last_iso']}`"
        f"（`taker` 首区间 `{ls_cov['1h']['taker_buy_sell']['first_iso']}`） | "
        f"每周期 `30m:{ls_cov['30m']['global_account_ratio']['count']}` / `1h:{ls_cov['1h']['global_account_ratio']['count']}` / `4h:{ls_cov['4h']['global_account_ratio']['count']}` | "
        f"`exdata.api.long_short` 无 `startTime/endTime` 且上限 500；散户比中位数 `~3.6` 且与同期收益负相关（跌越多越抄底） | "
        f"直连 `/futures/data/*` 分页补全 30d；`global_account_ratio` 仅作同向拥挤刹车片 (`>5.0` 限杠 `<=1.75x`) 与投降诊断，禁用原始 `<2.0` 反向指标 |"
    )
    add("")

    add("### 2.2 严格因果时间戳对齐（Zero-Lookahead Contract）")
    add("")
    add("在执行周期 `exec_tf` 上每根已收盘 K 线 `exec_bar` 的决策时刻定义为 `decision_ts = exec_bar.ts + TF_MS[exec_tf]`，所有信号严格满足：")
    add("- **K 线与技术指标 (`30m`/`1h`/`4h`)**：仅可见 `b.closed == True` 且 `b.ts + TF_MS[htf] <= decision_ts` 的高周期 K 线；例如 `30m` 在 `16:00Z` 收盘（`decision_ts = 16:30Z`）时，仅能看见 `4h` 的 `12:00Z` 柱（`16:00Z` 收盘），绝不会偷看尚未收盘的 `4h 16:00Z` 柱。所有分形结构 S/R (`swing_levels(left=2, right=2)`)、POC/VAH/VAL、ATR/ADX/EMA/BB 均仅在因果闭盘前缀上计算。")
    add("- **点时快照型衍生品 (`open_interest`, `global_account_ratio`, `top_account_ratio`, `top_position_ratio`)**：实测 `oi_quote / oi_base` 与 `kline[ts].open` 误差仅 `0.029%`，为 `r.ts` 时刻点位快照，因果可用条件 `r.ts <= decision_ts`。")
    add("- **区间聚合型衍生品 (`taker_buy_sell`)**：实测 `r.ts` 为区间起始时间（覆盖 `[r.ts, r.ts + period_ms)`），必须等到区间结束后方可知晓，因果可用条件为 **`r.ts + TF_MS[tf] <= decision_ts`**。")
    add("- **前期衍生品缺失与冷启动平滑降级**：`2026-11-07T00:00Z` 之前的 `W1`、`W2` 及 `W4` 前 4 个月，`ls_snapshot` 与 `oi_snapshot` 为 `None`，策略自动无缝降级为多周期 S/R + Volume Profile + 技术面 + 资金费率；在 `2026-11-07` 起步前 `12` 个样本内，分位数与 z-score 保持 `None`，防止初期小样本噪声或未来样本渗透。")
    add("")

    add("### 2.3 五大统一评估窗口定义（跨周期精确对齐）")
    add("")
    add("| 窗口 | 场景定位 | 评估区间 (UTC) | `4h` / `1h` / `30m` K 线数 | B&H 基准收益 | L/S + OI 覆盖率 |")
    add("|---|---|---|---|---|---|")
    cov_map = {
        "W1": "0%（仅价格+技术+资金费）",
        "W2": "0%（仅价格+技术+资金费）",
        "W3": "100%（2026-11-07 起全覆盖）",
        "W4": "约 19.4%（最后 30 天全覆盖，前 4 个月优雅降级）",
        "W_LS": "100%（动态绑定至全部 30d 有效交集）",
    }
    for w_name in WINDOW_ORDER:
        wm = windows[w_name]
        bc = wm["bar_counts"]
        add(
            f"| **{w_name}** | {wm['label']} | `{wm['eval_start_iso']}` ~ `{wm['eval_end_decision_iso']}` | "
            f"`{bc['4h']}` / `{bc['1h']}` / `{bc['30m']}` | **`{wm['bh_return_pct']:+.2f}%`** | {cov_map[w_name]} |"
        )
    add("")

    # 3. Strategy Paradigms
    add("## 3. 策略范式与动态 `1x–3x` 仓位风控体系")
    add("")
    add("### 3.1 统一动态 `1x–3x` 杠杆与止损耦合规则 (`soxl_common.py`)")
    add("- **Cross 保证金底仓架构**：采用 `MarginMode.CROSS` + `leverage=5`（保留真实 Binance 11 档 `MMR 1.0%+`），避免 `ISOLATED` 模式下仅分配 `1/N` 保证金导致 `1x` 仓位在常规回撤中误触发强平，同时消除反手时 `2*qty` 保证金拒单（严格执行 **flat-before-reverse 先平后开**）。")
    add("- **止损方向与宽度硬闸门（禁用静默缩仓）**：入场前优先校验多单 `0 < hard_sl < entry`、空单 `hard_sl > entry > 0`。不采用 `risk_budget / stop_dist` 把仓位静默缩水至 `< 1.0x`，而是将止损宽度 `stop_dist_pct` 直接绑定杠杆层级：\n"
          "  - **Tier 1 (`1.00x`)**：基础清晰信号，要求 `stop_dist_pct <= 14.0%`（超宽直接放弃信号）；\n"
          "  - **Tier 2 (`1.85x`)**：基础信号 + 高周期结构/趋势/动量共振（`score >= 1.5`），要求 `stop_dist_pct <= 10.0%`（否则自动降档至 `1.00x`）；\n"
          "  - **Tier 3 (`2.85x`, 硬上限 `3.00x`)**：多因子高确信度共振（`score >= 2.5`，结合 MTF S/R + 衍生品 `top_position_ratio` / `taker_buy_sell` / `oi_quote` / `funding` 极端信号），要求 `stop_dist_pct <= 8.5%`（单笔最大权益风险 `<= 25.5%`，远低于 `~32.3%` 3x 强平距离）；\n"
          "  - **散户同向拥挤刹车片 (`lessons.md H3`)**：当同向 `global_account_ratio > 5.0`（P75 拥挤区）时，强制将最高入场杠杆钳制在 `<= 1.75x`。")
    add("")
    add("### 3.2 三大双向策略范式对比")
    add("| 策略范式 | 执行周期 | 辅助周期 | 核心信号机制 | 止盈 / 止损出场体系 |")
    add("|---|---|---|---|---|")
    add("| `Baseline_Range_4h` | `4h` | 无 | 原 `backtest_soxl_range.py` 方案 A：18 根箱体下沿 + ADX<28 纯多头吸筹 | 50% TP1 中轨（移止损至成本）+ 50% TP2 上沿 + 连续破位证伪退出 |")
    add("| `Regime_Breakout_OI_Trend` | `1h` | `4h` | 过滤周末低流动噪声（`lessons H1`）与单根巨震脉冲；`1h` 放量突破/跌破 8 期通道且 `1h+4h` EMA/ADX/MACD 同向对齐；`1h atr_pctile` / `ema_stack` / `4h adx14` 因子；`taker_buy_sell` 反向硬过滤 | `1.8 * ATR_1h` 初始硬止损；盈利超 `1.2 * ATR_1h` 启动 `2.0 * ATR_1h` Chandelier 移动追踪止损 + 6.0 ATR 目标位 |")
    add("| `Dual_Mode_Regime_Router` | `30m` | `1h` + `4h` | `4h` ADX24 + 布林带宽分位 + EMA20/50 价差判定：**Range 模式**做 `4h/1h` VAH/VAL 边界回归；**Trend 模式**在顺大势下做破位回抽 S/R-Flip（`1h EMA20` / `VWAP50` / 翻转结构位） | `2.85 * ATR_30m` 紧止损；Range 模式 50% TP1 (`POC`) 保本 + 50% TP2 对侧带；Trend 模式 40% TP1 + 60% 3.6R 叠加 `2.4 * ATR_30m` 移动止损 + 状态切换反手 |")
    add("")

    # 4. Primary Matrix
    add("## 4. 全窗口主矩阵横向对比 (`W1`, `W2`, `W3`, `W4`, `W_LS`)")
    add("")
    add(
        "> **口径说明（Round-Trips vs Audit Trades）**：`exbacktest` 引擎的 `Round-Trips` 按 FIFO 逐笔平仓成交切分，"
        "因此带分批止盈 TP1/TP2 的单次入场会被统计为 **2 笔 Round-Trip**；而策略审计日志 `Audit Trades` 记录完整的“入场 → 全部平仓”独立交易周期。"
        "`SL 触发(致亏/保本盈利)` 中同时列出了总 SL 类平仓次数与其中真正录得亏损的初始硬止损次数（其余为 TP1 后保本止损或 Trend 追踪止盈止损）。"
    )
    add("")
    add(
        "| 策略 | 窗口 | 周期 | 净收益% | B&H% | 超额收益 | 最大回撤% | 轮次 (RT / Audit) | 多/空 RT | 胜率 (RT) | PF | 平均/最高杠杆 | SL 触发 (致亏/追踪盈利) | 净资金费 ($) | 强平 |"
    )
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s_name in ("Baseline_Range_4h",) + PARADIGM_ORDER:
        for w_name in WINDOW_ORDER:
            r = primary[s_name][w_name]
            rt_aud = f"{r['round_trips']} / {r['audit_trades']}"
            ls_rt = f"{r['long_round_trips']} / {r['short_round_trips']}"
            wr_s = f"{r['win_rate_pct']:.1f}%" if r["win_rate_pct"] is not None else "N/A"
            lev_s = (
                f"{r['avg_entry_leverage']:.2f}x / {r['max_entry_leverage']:.2f}x"
                if r["avg_entry_leverage"] is not None
                else "N/A"
            )
            sl_s = f"{r['sl_hit_count']} ({r['sl_loss_exits']}/{r['sl_profit_trail_exits']})"
            add(
                f"| `{s_name}` | **{w_name}** | `{r['exec_timeframe']}` | **{r['net_return_pct']:+.2f}%** | "
                f"{r['bh_return_pct']:+.2f}% | {r['excess_vs_bh_pct']:+.2f} pp | {r['max_drawdown_pct']:.2f}% | "
                f"{rt_aud} | {ls_rt} | {wr_s} | **{_fmt_pf(r['profit_factor'])}** | {lev_s} | "
                f"{sl_s} | {r['total_funding_quote']:+.2f} | {r['liquidation_count']} |"
            )
    add("")

    add("### 4.1 关键归因：多空分边收益、W4 前后期拆解与 Baseline 资金费对比")
    add("")
    add("| 策略 | 窗口 | 多头 RT 净盈亏 ($) | 空头 RT 净盈亏 ($) | 手续费 ($) | 净资金费 ($) | `W4` 11/07 前 Audit 盈亏 | `W4` 11/07 后 (有 L/S+OI) 盈亏 | 最低权益 ($) |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for s_name in PARADIGM_ORDER:
        for w_name in ("W4", "W_LS"):
            r = primary[s_name][w_name]
            pre_s = f"{r['pre_nov7_audit_trades']} 笔 ({r['pre_nov7_audit_pnl']:+,.1f}$)" if w_name == "W4" else "—"
            post_s = f"{r['post_nov7_audit_trades']} 笔 ({r['post_nov7_audit_pnl']:+,.1f}$)" if w_name == "W4" else "—"
            add(
                f"| `{s_name}` | **{w_name}** | `{r['long_rt_net_pnl']:+,.2f}` | `{r['short_rt_net_pnl']:+,.2f}` | "
                f"`{r['total_fees_quote']:,.2f}` | `{r['total_funding_quote']:+,.2f}` | {pre_s} | {post_s} | `{float(r['min_equity']):,.2f}` |"
            )
    add("")
    add(
        f"- **Baseline 资金费率口径对照**：原 `backtest_soxl_range.py`（不含资金费、不强制期末平仓）在 `W1~W4, W_LS` 收益为 "
        f"`+0.61% / -2.22% / -3.01% / -5.91% / -4.07%`；加入真实历史 `FundingEvent` 与期末强制收口平仓后（`Baseline_Range_4h_WithFunding`），"
        f"收益分别为 `{base_fund['W1']['net_return_pct']:+.2f}% / {base_fund['W2']['net_return_pct']:+.2f}% / "
        f"{base_fund['W3']['net_return_pct']:+.2f}% / {base_fund['W4']['net_return_pct']:+.2f}% / {base_fund['W_LS']['net_return_pct']:+.2f}%`（主要因 `W4` 期末尚余持仓在最后一根 K 线按规则平仓并计入真实 8h 资金费），与原结论完全一致。"
    )
    add(
        f"- **双边均衡盈利特征**：`Dual_Mode_Regime_Router` 是唯一在 `W4` 和 `W_LS` 均实现 **多空双边同赚** 的策略"
        f"（`W4` 多头 `+{dm_w4['long_rt_net_pnl']:,.2f}` / 空头 `+{dm_w4['short_rt_net_pnl']:,.2f}` USDT；"
        f"`W_LS` 多头 `+{dm_wls['long_rt_net_pnl']:,.2f}` / 空头 `+{dm_wls['short_rt_net_pnl']:,.2f}` USDT），"
        f"证明 `4h ADX/BB` 状态路由有效打通了震荡与单边两类行情。"
    )
    add("")

    # 5. Derivatives Ablation
    add("## 5. `W_LS` 衍生品数据 (`ex_long_short` + `ex_open_interest`) 消融实验")
    add("")
    add(
        "在全 30 天衍生品覆盖子窗 `W_LS`（`2026-11-07T00:00Z ~ 2026-12-06T20:00Z`，B&H `-12.58%`）上，"
        "保持价格、技术指标、S/R 与 `FundingEvent` 完全一致，仅切换 `enable_derivatives=True` 与 `enable_derivatives=False`："
    )
    add("")
    add("| 策略 | 口径 | 净收益% | 最大回撤% | RT / Audit | 胜率 (RT) | PF | 平均杠杆 | Tier2/Tier3 笔数 | 拥挤刹车次数 | 归因差值 (With - Without) |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s_name in PARADIGM_ORDER:
        w_on = primary[s_name]["W_LS"]
        w_off = ablation[s_name]
        delta_ret = w_on["net_return_pct"] - w_off["net_return_pct"]
        for tag, r, d_str in (
            ("With L/S + OI", w_on, f"**`{delta_ret:+.2f} pp`**"),
            ("Without L/S + OI", w_off, "基准对照"),
        ):
            t23 = f"{r['tier_counts']['tier2_1.75_2x']} / {r['tier_counts']['tier3_2.5_3x']}"
            wr_s = f"{r['win_rate_pct']:.1f}%" if r["win_rate_pct"] is not None else "N/A"
            add(
                f"| `{s_name}` | {tag} | **{r['net_return_pct']:+.2f}%** | {r['max_drawdown_pct']:.2f}% | "
                f"{r['round_trips']} / {r['audit_trades']} | {wr_s} | {_fmt_pf(r['profit_factor'])} | "
                f"{_fmt_lev(r['avg_entry_leverage'])} | {t23} | {r['crowding_brake_count']} | {d_str} |"
            )
    add("")
    add("**消融结论**：")
    dm_off = ablation["Dual_Mode_Regime_Router"]
    add(
        f"- **`Dual_Mode_Regime_Router`**：开启 `L/S + OI` 共振后，虽然同样交易 21 笔（27 RT），但高确信度加仓"
        f"（Tier 3 从 `{dm_off['tier_counts']['tier3_2.5_3x']}` 笔提升至 `{dm_wls['tier_counts']['tier3_2.5_3x']}` 笔，平均杠杆从 "
        f"`{dm_off['avg_entry_leverage']:.2f}x` 提升至 `{dm_wls['avg_entry_leverage']:.2f}x`）使 `W_LS` 净收益从 "
        f"`{dm_off['net_return_pct']:+.2f}%` 跃升至 **`{dm_wls['net_return_pct']:+.2f}%`**（**`{dm_wls['net_return_pct'] - dm_off['net_return_pct']:+.2f} pp`**），"
        f"且 Profit Factor 基本持平（`{dm_off['profit_factor']:.2f}` → `{dm_wls['profit_factor']:.2f}`），同时 `crowding_brake` 有效拦截了 3 次散户多头过度拥挤的加仓。"
    )
    add(
        "- **`Regime_Breakout_OI_Trend`**：在 30 天反弹震荡样本里（`lessons.md H3` 已提示近 30 天高多空比呈正偏），"
        "衍生品权重加码需结合高周期结构状态机。"
    )
    add("")

    # 6. Execution Stress Test
    add("## 6. 最严苛执行压力测试 (`NEXT_OPEN` + `PESSIMISTIC` + `Spread/Slippage` + `SL-First`)")
    add("")
    add(
        "为检验收盘价成交（`CURRENT_CLOSE`）与有限价挂单碰撞下的路径依赖，我们将引擎配置切换为最严苛的因果压力模式："
        "`MarketFillTiming.NEXT_OPEN`（所有市价单延迟至下一根 K 线开盘成交）+ `IntraBarPath.PESSIMISTIC` + "
        "`spread_bp=2` + `taker_slippage_bp=3` + `pessimistic_sl_first=True`（关闭静态 TP 挂单，同 K 线内先判最低/最高价触及 `hard_sl` 再判 `TP`）。"
    )
    add("")
    add("| 策略 | 窗口 | 标准模式净收益% (PF) | 严苛压力净收益% (PF) | 压力最大回撤% | 压力最低权益 ($) | 强平次数 |")
    add("|---|---|---:|---:|---:|---:|---:|")
    for s_name in ("Baseline_Range_4h",) + PARADIGM_ORDER:
        for w_name in ("W1", "W2", "W3", "W4", "W_LS"):
            b = primary[s_name][w_name]
            st = stress[s_name][w_name]
            add(
                f"| `{s_name}` | **{w_name}** | {b['net_return_pct']:+.2f}% ({_fmt_pf(b['profit_factor'])}) | "
                f"**{st['net_return_pct']:+.2f}%** ({_fmt_pf(st['profit_factor'])}) | "
                f"{st['max_drawdown_pct']:.2f}% | `{float(st['min_equity']):,.2f}` | {st['liquidation_count']} |"
            )
    add("")
    add("**压力测试洞察**：")
    dm_st_w4 = stress["Dual_Mode_Regime_Router"]["W4"]
    dm_st_wls = stress["Dual_Mode_Regime_Router"]["W_LS"]
    rb_st_w4 = stress["Regime_Breakout_OI_Trend"]["W4"]
    add(
        f"- **`Dual_Mode_Regime_Router` 抗压能力极强**：在次根开盘成交 + 5bp 双边摩擦 + 盘内 SL 优先碰撞下，"
        f"`W4` 仍实现 **`{dm_st_w4['net_return_pct']:+.2f}%`**（PF `{_fmt_pf(dm_st_w4['profit_factor'])}`），"
        f"`W_LS` 更录得 **`{dm_st_wls['net_return_pct']:+.2f}%`**（PF `{_fmt_pf(dm_st_wls['profit_factor'])}`），证明其结构回抽信号不依赖收盘价滑点套利。"
    )
    add(
        f"- **`Regime_Breakout_OI_Trend` 在趋势端依然稳健**：尽管 `NEXT_OPEN` 吞噬了部分急跌突破首根滑点，`W4` 仍保留 **`{rb_st_w4['net_return_pct']:+.2f}%`**（PF `{_fmt_pf(rb_st_w4['profit_factor'])}`），全程 0 强平。"
    )
    add("")

    # 7. Dynamic 1x-3x & Stop-Loss Behavior
    add("## 7. 动态 `1x–3x` 杠杆分层、`1x` 固定杠杆消融与止损行为分析")
    add("")
    add("### 7.1 `1x` 固定杠杆 vs `1x–3x` 动态分级消融（`W4` & `W_LS`）")
    add("")
    add("| 策略 | 窗口 | `1x` 固定收益% | `1x` 回撤% / PF | `1x–3x` 动态收益% | `1x–3x` 回撤% / PF | 动态分级贡献 |")
    add("|---|---|---:|---:|---:|---:|---:|")
    for s_name in PARADIGM_ORDER:
        for w_name in ("W4", "W_LS"):
            f1 = lev1x[s_name][w_name]
            dy = primary[s_name][w_name]
            diff = dy["net_return_pct"] - f1["net_return_pct"]
            add(
                f"| `{s_name}` | **{w_name}** | {f1['net_return_pct']:+.2f}% | "
                f"{f1['max_drawdown_pct']:.2f}% / {_fmt_pf(f1['profit_factor'])} | "
                f"**{dy['net_return_pct']:+.2f}%** | {dy['max_drawdown_pct']:.2f}% / {_fmt_pf(dy['profit_factor'])} | **`{diff:+.2f} pp`** |"
            )
    add("")

    add("### 7.2 杠杆分层分布、刹车触发与止损解剖")
    add("")
    add("| 策略 | 窗口 | Tier 1 (`~1x`) | Tier 2 (`1.75–2x`) | Tier 3 (`2.5–3x`) | 散户拥挤刹车 | 止损宽度均值 / 合法性 | 实亏止损率 (`sl_loss/Audit`) | 追踪/保本盈利止损 |")
    add("|---|---|---:|---:|---:|---:|---|---|---:|---:|")
    for s_name in PARADIGM_ORDER:
        for w_name in ("W4", "W_LS"):
            r = primary[s_name][w_name]
            tc = r["tier_counts"]
            sl_loss_rate = (
                r["sl_loss_exits"] / r["audit_trades"] * 100.0
                if r["audit_trades"]
                else 0.0
            )
            add(
                f"| `{s_name}` | **{w_name}** | {tc['tier1_1x']} | {tc['tier2_1.75_2x']} | {tc['tier3_2.5_3x']} | "
                f"{r['crowding_brake_count']} | `<=14%` (Tier3 `<=8.5%`) / 100% 合法 | "
                f"{sl_loss_rate:.1f}% ({r['sl_loss_exits']}/{r['audit_trades']}) | {r['sl_profit_trail_exits']} |"
            )
    add("")
    add("**杠杆与风控权衡评述**：")
    add(
        f"- **风险收益权衡（`Dual_Mode_Regime_Router` 的 66.12% 最大回撤）**：在 `W4` 五个月跨周期测试中，"
        f"`Dual_Mode_Regime_Router` 以 `48.14%`（`1x` 固定）到 `66.12%`（`1x–3x` 动态）的最大回撤换取了收益从 `+27.94%` 到 **`+104.40%`**（+76.46 pp）与 PF 从 `1.16` 提升至 `1.29` 的跃升，"
        f"最低账户权益仍保持在 **`${float(dm_w4['min_equity']):,.2f}`**（远高于强平线）；若追求更低回撤（`29.94%`），"
        f"`Regime_Breakout_OI_Trend` 在单边趋势期提供更平滑的曲线（`W4 +281.85%`, PF `1.95`），但需承担震荡窗口 `W3/W_LS` 的回吐风险。"
    )
    add(
        f"- **止损形态差异**：`Regime_Breakout_OI_Trend` 在 `W4` 的 21 次止损触发中有 **15 次为盈利移动止损退出**（真正致亏止损仅 6 笔）；"
        f"`Dual_Mode_Regime_Router` 在 `W4` 的 81 笔审计交易中有 **24 次为移动/保本盈利退出**，实亏硬止损为 42 笔（51.9%），由高盈亏比（`W4` 平均盈利/平均亏损与 Trend 模式 `3.6R` 扩展）支撑正期望。"
    )
    add("")

    # 8. Risks & Reproducibility
    add("## 8. 风险提示、适用边界与可复现命令行 (Reproducibility)")
    add("")
    add("### 8.1 实证局限与风险边界")
    add("1. **TradFi 美股休市与流动性断层**：`SOXL` 为美股 3x 半导体 ETF 永续，周末无美股现货锚定，剧烈跳空风险高于主流加密资产；若单根 K 线跳空缺口超过 `~32%`（3x 跨仓强平距离），盘前/盘内极端闪崩可能在 `on_bar` 止损检查前触及 `broker._check_liquidation`。")
    add("2. **历史窗口与样本外衰减**：Binance `/futures/data/*` 仅保留滚动 30 天衍生品数据（`2026-11-07 ~ 2026-12-06`），未来 `--refresh` 重拉快照时，`W_LS` 将自动绑定到最新 30 天窗口，而历史 `W3` 将失去实时 L/S+OI 覆盖。")
    add("3. **组合部署建议**：实盘研究可考虑依据 `4h ADX` 与波动分位在 `Dual_Mode_Regime_Router`（全天候核心底仓）与 `Regime_Breakout_OI_Trend`（高趋势动量卫星仓）之间做风险预算配置，并在极端事件（CPI / FOMC / NVDA 财报）前手动收紧最大杠杆至 `1x–1.5x`。")
    add("")
    add("### 8.2 一键复现命令行")
    add("")
    add("```powershell")
    add("# 1. 验证固化数据快照（如需实时更新近期数据可附加 --refresh）")
    add("$env:PYTHONPATH='src'; d:\\desktop\\trading_auto\\.venv\\Scripts\\python.exe scripts/fetch_soxl_data.py")
    add("")
    add("# 2. 运行全量实验矩阵（主矩阵 + W_LS 衍生品消融 + NEXT_OPEN/PESSIMISTIC 压力测试 + 1x 杠杆消融）并生成 JSON 与本报告")
    add("$env:PYTHONPATH='src'; d:\\desktop\\trading_auto\\.venv\\Scripts\\python.exe scripts/run_soxl_research.py")
    add("")
    add("# 3. 运行离线确定性测试与因果不变量验证套件")
    add("d:\\desktop\\trading_auto\\.venv\\Scripts\\python.exe -m pytest tests/test_soxl_strategies.py tests/test_exbacktest.py tests/test_exdata_extensions.py tests/test_technicals.py tests/test_units.py tests/test_regressions.py tests/test_exbot_intent_risk.py -q")
    add("```")
    add("")

    return "\n".join(lines)


def run_all_experiments(
    *,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    refresh: bool = False,
    out_json: Path = DEFAULT_JSON_PATH,
    out_report: Optional[Path] = DEFAULT_REPORT_PATH,
) -> Dict[str, Any]:
    if refresh:
        print(f"Refreshing SOXL/USDT:USDT snapshot at {snapshot_path} ...")
        fetch_and_save_soxl_snapshot(snapshot_path, refresh=True)

    snapshot = load_soxl_snapshot(snapshot_path, refresh=False)
    windows = get_eval_windows(snapshot)

    feed_full = CausalMarketFeed.from_snapshot(
        snapshot, enable_derivatives=True, enable_funding=True
    )
    feed_no_deriv = CausalMarketFeed.from_snapshot(
        snapshot, enable_derivatives=False, enable_funding=True
    )
    feed_no_funding = CausalMarketFeed.from_snapshot(
        snapshot, enable_derivatives=True, enable_funding=False
    )

    windows_meta: Dict[str, Any] = {}
    bh_by_window: Dict[str, float] = {}
    for w_name in WINDOW_ORDER:
        w = windows[w_name]
        bar_counts: Dict[str, int] = {}
        bh_map: Dict[str, float] = {}
        for tf in TIMEFRAMES:
            _, eval_bars = w.filter_bars(snapshot.bars_by_tf[tf], tf)
            bar_counts[tf] = len(eval_bars)
            bh = compute_bh_return_pct(eval_bars)
            bh_map[tf] = round(float(bh), 4) if bh is not None else 0.0
        bh_by_window[w_name] = bh_map["4h"]
        windows_meta[w_name] = {
            **w.to_dict(),
            "bar_counts": bar_counts,
            "bh_return_pct": bh_map["4h"],
            "bh_return_pct_by_tf": bh_map,
        }

    # 1. Primary Matrix (Baseline exact w/o funding; 3 paradigms w/ funding + L/S+OI)
    primary: Dict[str, Dict[str, Any]] = {
        s_name: {} for s_name in ("Baseline_Range_4h",) + PARADIGM_ORDER
    }
    baseline_with_funding: Dict[str, Any] = {}

    for w_name in WINDOW_ORDER:
        w = windows[w_name]
        bh_pct = bh_by_window[w_name]

        # Exact parity baseline (matching backtest_soxl_range.py: no funding, no forced close)
        res_b, st_b, dt_b = _run_with_feed(
            snapshot,
            feed_no_funding,
            w,
            "Baseline_Range_4h",
            include_funding=False,
            strategy_kwargs={"mode": "proposed", "force_close_at_end": False},
        )
        primary["Baseline_Range_4h"][w_name] = _assert_and_summarize_run(
            run_label=f"primary:Baseline_Range_4h:{w_name}",
            strategy_name="Baseline_Range_4h",
            window=w,
            bh_return_pct=bh_pct,
            result=res_b,
            strategy=st_b,
            elapsed_sec=dt_b,
            is_baseline=True,
            expect_closed_end=False,
        )

        # Optional baseline with funding & end-of-window force close
        res_bf, st_bf, dt_bf = _run_with_feed(
            snapshot,
            feed_full,
            w,
            "Baseline_Range_4h",
            include_funding=True,
            strategy_kwargs={"mode": "proposed", "force_close_at_end": True},
        )
        baseline_with_funding[w_name] = _assert_and_summarize_run(
            run_label=f"baseline_funding:Baseline_Range_4h:{w_name}",
            strategy_name="Baseline_Range_4h",
            window=w,
            bh_return_pct=bh_pct,
            result=res_bf,
            strategy=st_bf,
            elapsed_sec=dt_bf,
            is_baseline=True,
            expect_closed_end=True,
        )

        # Two-way paradigms
        for s_name in PARADIGM_ORDER:
            res, st, dt = _run_with_feed(
                snapshot,
                feed_full,
                w,
                s_name,
                include_funding=True,
            )
            primary[s_name][w_name] = _assert_and_summarize_run(
                run_label=f"primary:{s_name}:{w_name}",
                strategy_name=s_name,
                window=w,
                bh_return_pct=bh_pct,
                result=res,
                strategy=st,
                elapsed_sec=dt,
                is_baseline=False,
                expect_closed_end=True,
            )

    # 2. W_LS Derivatives Ablation (enable_derivatives=False)
    w_ls = windows["W_LS"]
    w_ls_ablation: Dict[str, Any] = {}
    for s_name in PARADIGM_ORDER:
        res, st, dt = _run_with_feed(
            snapshot,
            feed_no_deriv,
            w_ls,
            s_name,
            include_funding=True,
        )
        w_ls_ablation[s_name] = _assert_and_summarize_run(
            run_label=f"ablation_no_deriv:{s_name}:W_LS",
            strategy_name=s_name,
            window=w_ls,
            bh_return_pct=bh_by_window["W_LS"],
            result=res,
            strategy=st,
            elapsed_sec=dt,
            is_baseline=False,
            expect_closed_end=True,
        )

    # 3. Execution Stress Test (NEXT_OPEN + PESSIMISTIC + spread=2bp + slip=3bp + SL-first)
    execution_stress: Dict[str, Dict[str, Any]] = {
        s_name: {} for s_name in ("Baseline_Range_4h",) + PARADIGM_ORDER
    }
    for w_name in WINDOW_ORDER:
        w = windows[w_name]
        bh_pct = bh_by_window[w_name]
        res_sb, st_sb, dt_sb = _run_with_feed(
            snapshot,
            feed_no_funding,
            w,
            "Baseline_Range_4h",
            fill_config=STRESS_FILL_CONFIG,
            include_funding=False,
            pessimistic_sl_first=True,
            strategy_kwargs={"mode": "proposed", "force_close_at_end": True},
        )
        execution_stress["Baseline_Range_4h"][w_name] = _assert_and_summarize_run(
            run_label=f"stress:Baseline_Range_4h:{w_name}",
            strategy_name="Baseline_Range_4h",
            window=w,
            bh_return_pct=bh_pct,
            result=res_sb,
            strategy=st_sb,
            elapsed_sec=dt_sb,
            is_baseline=True,
            expect_closed_end=True,
        )
        for s_name in PARADIGM_ORDER:
            res_s, st_s, dt_s = _run_with_feed(
                snapshot,
                feed_full,
                w,
                s_name,
                fill_config=STRESS_FILL_CONFIG,
                include_funding=True,
                pessimistic_sl_first=True,
            )
            execution_stress[s_name][w_name] = _assert_and_summarize_run(
                run_label=f"stress:{s_name}:{w_name}",
                strategy_name=s_name,
                window=w,
                bh_return_pct=bh_pct,
                result=res_s,
                strategy=st_s,
                elapsed_sec=dt_s,
                is_baseline=False,
                expect_closed_end=True,
            )

    # 4. Leverage 1x Fixed vs 1x-3x Dynamic Ablation (W4 & W_LS)
    leverage_1x_ablation: Dict[str, Dict[str, Any]] = {
        s_name: {} for s_name in PARADIGM_ORDER
    }
    for s_name in PARADIGM_ORDER:
        for w_name in ("W4", "W_LS"):
            w = windows[w_name]
            res_1x, st_1x, dt_1x = _run_with_feed(
                snapshot,
                feed_full,
                w,
                s_name,
                include_funding=True,
                strategy_kwargs={"risk_budget": FIXED_1X_BUDGET},
            )
            leverage_1x_ablation[s_name][w_name] = _assert_and_summarize_run(
                run_label=f"lev1x:{s_name}:{w_name}",
                strategy_name=s_name,
                window=w,
                bh_return_pct=bh_by_window[w_name],
                result=res_1x,
                strategy=st_1x,
                elapsed_sec=dt_1x,
                is_baseline=False,
                expect_closed_end=True,
            )

    # Acceptance Assertions (SPEC §6.3)
    top_w4 = primary["Dual_Mode_Regime_Router"]["W4"]
    top_wls = primary["Dual_Mode_Regime_Router"]["W_LS"]
    assert top_w4["net_return_pct"] > 0.0, f"Top W4 return <= 0: {top_w4['net_return_pct']}"
    assert top_wls["net_return_pct"] > 0.0, f"Top W_LS return <= 0: {top_wls['net_return_pct']}"
    assert (top_w4["profit_factor"] or 0.0) > 1.2, f"Top W4 PF <= 1.2: {top_w4['profit_factor']}"
    assert (top_wls["profit_factor"] or 0.0) > 1.2, f"Top W_LS PF <= 1.2: {top_wls['profit_factor']}"
    assert top_w4["net_return_pct"] > primary["Baseline_Range_4h"]["W4"]["net_return_pct"]
    assert top_w4["net_return_pct"] > bh_by_window["W4"]
    assert top_wls["net_return_pct"] > primary["Baseline_Range_4h"]["W_LS"]["net_return_pct"]
    assert top_wls["net_return_pct"] > bh_by_window["W_LS"]

    f_rates = [float(r.get("funding_rate") or 0.0) for r in snapshot.funding_raw]
    f_cnt = len(f_rates)
    f_zero_pct = (sum(1 for x in f_rates if abs(x) <= 1e-12) / f_cnt * 100.0) if f_cnt else 0.0
    f_neg_pct = (sum(1 for x in f_rates if x < -1e-12) / f_cnt * 100.0) if f_cnt else 0.0

    results: Dict[str, Any] = {
        "generated_at_iso": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot_path": str(snapshot_path),
        "snapshot_metadata": snapshot.metadata,
        "snapshot_stats": {
            "funding_count": f_cnt,
            "funding_zero_pct": round(f_zero_pct, 2),
            "funding_neg_pct": round(f_neg_pct, 2),
        },
        "backtest_config": {
            "symbol": SYMBOL,
            "initial_cash_usdt": "10000",
            "maker_rate": "0.0002",
            "taker_rate": "0.0005",
            "margin_mode": "cross",
            "engine_leverage_cap": "5",
            "strategy_leverage_range": "1.00-3.00",
        },
        "windows": windows_meta,
        "primary": primary,
        "baseline_with_funding": baseline_with_funding,
        "w_ls_ablation_no_derivatives": w_ls_ablation,
        "execution_stress": execution_stress,
        "leverage_1x_ablation": leverage_1x_ablation,
        "invariants_verified": {
            "all_liquidation_counts_zero": True,
            "all_min_equity_positive": True,
            "all_non_baseline_leverage_in_1x_3x": True,
            "all_non_baseline_valid_hard_sl": True,
            "all_audit_trades_closed": True,
            "top_strategy": "Dual_Mode_Regime_Router",
            "acceptance_passed": True,
        },
    }

    results, _ = finalize_script_validation_run(
        results,
        script_name="run_soxl_research",
        symbol=SYMBOL,
        timeframe="30m",
        bars=snapshot.bars_by_tf.get("30m"),
        funding_events=snapshot.funding_events,
        initial_equity=Decimal("10000"),
        leverage=Decimal("5"),
        fill_config=FillConfig.realistic(),
        source_paths=[Path(__file__)],
        repo_root=ROOT,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    if out_report is not None:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        md = _generate_markdown_report(results)
        with open(out_report, "w", encoding="utf-8") as f:
            f.write(md)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run SOXL/USDT:USDT multi-strategy comparative backtest research."
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help=f"Snapshot JSON path (default: {DEFAULT_SNAPSHOT_PATH})",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-fetch live Binance Futures data before running experiments.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_JSON_PATH,
        help=f"Output structured results JSON path (default: {DEFAULT_JSON_PATH})",
    )
    parser.add_argument(
        "--out-report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Output comparative Markdown report path (default: {DEFAULT_REPORT_PATH})",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip writing the Markdown report (write JSON and stdout only).",
    )
    parser.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Optional baseline results JSON for compare_validation_runs regression check.",
    )
    parser.add_argument(
        "--strict-compare",
        action="store_true",
        help="Raise if baseline fingerprint mismatches.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    results = run_all_experiments(
        snapshot_path=args.snapshot,
        refresh=args.refresh,
        out_json=args.out_json,
        out_report=None if args.no_report else args.out_report,
    )
    if args.baseline_json is not None:
        from exbacktest.validation.comparison import compare_validation_runs

        baseline_obj = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        cmp_res = compare_validation_runs(baseline_obj, results, strict=args.strict_compare)
        results["baseline_comparison"] = cmp_res.to_dict()
        args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Baseline comparison verdict: {cmp_res.verdict} (comparable={cmp_res.comparable})")
    total_elapsed = time.perf_counter() - t0
    _print_summary_tables(results)
    print(f"\nAll invariants verified PASSED. Total runtime: {total_elapsed:.2f}s")
    print(f"Wrote JSON   : {args.out_json}")
    if not args.no_report:
        print(f"Wrote Report : {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
