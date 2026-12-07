# -*- coding: utf-8 -*-
"""Fetch and cache SOXL/USDT:USDT Binance Futures dataset for backtesting."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from strategies.soxl_data import (  # noqa: E402
    DEFAULT_SNAPSHOT_PATH,
    TIMEFRAMES,
    compute_bh_return_pct,
    fetch_and_save_soxl_snapshot,
    get_eval_windows,
    is_valid_snapshot_file,
    load_soxl_snapshot,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch SOXL/USDT:USDT Binance Futures klines, funding, OI, and L/S snapshot."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help=f"Output snapshot JSON path (default: {DEFAULT_SNAPSHOT_PATH})",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force live re-fetch even if a valid snapshot already exists.",
    )
    args = parser.parse_args()

    existed_valid = is_valid_snapshot_file(args.out)
    if existed_valid and not args.refresh:
        print(f"Using existing valid snapshot (pass --refresh to overwrite): {args.out}")
    else:
        action = "Refreshing" if existed_valid else "Fetching initial"
        print(f"{action} SOXL/USDT:USDT snapshot -> {args.out} ...")
        fetch_and_save_soxl_snapshot(args.out, refresh=args.refresh)

    snap = load_soxl_snapshot(args.out, refresh=False)
    meta = snap.metadata
    print(f"Snapshot TS: {meta.get('snapshot_iso')} ({meta.get('snapshot_ts')})")
    print(
        f"Derivatives coverage start: {meta.get('derivatives_coverage_start_iso')} | "
        f"L/S start: {meta.get('ls_start_iso')} | "
        f"Latest common closed decision TS: {meta.get('latest_common_closed_decision_iso')}"
    )
    for tf in TIMEFRAMES:
        bars = snap.bars_by_tf[tf]
        vol_ok = all(b.volume > 0 for b in bars)
        print(
            f"  klines[{tf:3s}]: count={len(bars):5d} | "
            f"first={bars[0].ts} last={bars[-1].ts} | all(vol>0)={vol_ok}"
        )
    print(
        f"  funding     : count={len(snap.funding_raw):5d} "
        f"(events={len(snap.funding_events)})"
    )
    for tf in TIMEFRAMES:
        oi_rows = snap.open_interest[tf]
        ls_counts = {k: len(v) for k, v in snap.long_short[tf].items()}
        print(f"  deriv[{tf:3s}]  : oi={len(oi_rows):4d} | ls={ls_counts}")

    windows = get_eval_windows(snap)
    for w_name, w in windows.items():
        _, eval_4h = w.filter_bars(snap.bars_by_tf["4h"], "4h")
        _, eval_1h = w.filter_bars(snap.bars_by_tf["1h"], "1h")
        _, eval_30m = w.filter_bars(snap.bars_by_tf["30m"], "30m")
        bh_4h = compute_bh_return_pct(eval_4h)
        bh_1h = compute_bh_return_pct(eval_1h)
        bh_30m = compute_bh_return_pct(eval_30m)
        print(
            f"  window {w_name:4s} : 4h={len(eval_4h):4d} (B&H {bh_4h:+.2f}%) | "
            f"1h={len(eval_1h):4d} (B&H {bh_1h:+.2f}%) | "
            f"30m={len(eval_30m):4d} (B&H {bh_30m:+.2f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
