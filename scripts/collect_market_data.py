# -*- coding: utf-8 -*-
"""SOXL 定时数据归集器 CLI（K 线：Binance；特色数据：Binance + OKX；支持断档自动补全）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import threading
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from strategies.market_collector import (  # noqa: E402
    ASSET_PRESETS,
    DEFAULT_ARCHIVE_DB_PATH,
    DEFAULT_ASSETS,
    DEFAULT_HOT_RETENTION_DAYS,
    DEFAULT_INITIAL_START_ISO,
    DEFAULT_TIMEFRAMES,
    SOXLArchiveStore,
    SOXLDataCollector,
    TF_MS,
)
from strategies.archive_backup import (  # noqa: E402
    DEFAULT_BACKUP_KEEP_DAYS,
    run_backup_pipeline,
)
from strategies.soxl_data import DEFAULT_SNAPSHOT_PATH  # noqa: E402


def _print_summary(summary: Dict[str, Any]) -> None:
    print(
        f"[{summary['finished_iso']}] status={summary['status']} "
        f"rows_upserted={summary['rows_upserted']} gaps_filled={summary['gaps_filled']} "
        f"streams={summary['succeeded_streams']}/{summary['attempted_streams']}"
    )
    if summary.get("errors"):
        for err in summary["errors"]:
            print(f"  ERROR {err['stream']}: {err['error']}", file=sys.stderr)


def _print_status(cov: Dict[str, Any]) -> None:
    print(f"SOXL Archive DB: {cov['db_path']}")
    for section in (
        "klines",
        "funding_rates",
        "open_interest",
        "long_short_ratios",
        "taker_buy_sell",
        "market_snapshots",
    ):
        rows = cov.get(section) or []
        print(f"\n[{section}] ({len(rows)} series)")
        for r in rows:
            parts: List[str] = [str(r.get("exchange", ""))]
            if r.get("symbol"):
                parts.append(str(r["symbol"]))
            if r.get("timeframe"):
                parts.append(str(r["timeframe"]))
            if r.get("series"):
                parts.append(str(r["series"]))
            label = " | ".join(parts)
            gap_str = (
                f" | gaps={r['internal_gap_count']}"
                if "internal_gap_count" in r
                else ""
            )
            print(
                f"  {label:<58s} count={r['count']:6d} | "
                f"{r['first_iso']} -> {r['last_iso']}{gap_str}"
            )
    storage = cov.get("storage") or {}
    if storage:
        db_mb = round(int(storage.get("db_size_bytes") or 0) / (1024 * 1024), 2)
        print(
            f"\n[storage] hot_rows={storage.get('hot_rows', 0)} "
            f"cold_rows={storage.get('cold_rows', 0)} "
            f"chunks={storage.get('cold_chunks', 0)} "
            f"ratio={storage.get('compression_ratio', 0)}x "
            f"savings={storage.get('savings_pct', 0)}% "
            f"db_size={db_mb}MB"
        )
    runs = cov.get("recent_runs") or []
    if runs:
        print(f"\n[recent_runs] (last {len(runs)})")
        for run in runs:
            print(
                f"  #{run['id']} {run['started_iso']} mode={run['mode']} "
                f"status={run['status']} rows={run['rows_upserted']} gaps_filled={run['gaps_filled']}"
            )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SOXL data collector (Binance klines + Binance/OKX derivatives) with gap auto-fill."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_ARCHIVE_DB_PATH,
        help=f"SQLite archive path (default: {DEFAULT_ARCHIVE_DB_PATH})",
    )
    parser.add_argument(
        "--assets",
        default=",".join(a.name for a in DEFAULT_ASSETS),
        help=f"Comma-separated assets (default: {','.join(a.name for a in DEFAULT_ASSETS)})",
    )
    parser.add_argument(
        "--timeframes",
        default=",".join(DEFAULT_TIMEFRAMES),
        help=f"Comma-separated timeframes (default: {','.join(DEFAULT_TIMEFRAMES)})",
    )
    parser.add_argument(
        "--initial-start",
        default=DEFAULT_INITIAL_START_ISO,
        help=f"Initial backfill UTC ISO timestamp (default: {DEFAULT_INITIAL_START_ISO})",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print archive coverage and gap summary offline without fetching.",
    )
    parser.add_argument(
        "--seed-snapshot",
        type=Path,
        nargs="?",
        const=DEFAULT_SNAPSHOT_PATH,
        default=None,
        help="Import an existing soxl_usdt_fut_snapshot.json into SQLite before collecting.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one collection + gap-fill cycle and exit.",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run continuously on a schedule (catches up downtime on startup).",
    )
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=1800,
        help="Collection interval in seconds for --daemon mode (default: 1800 = 30m).",
    )
    parser.add_argument(
        "--no-align",
        action="store_true",
        help="Disable wall-clock interval alignment in --daemon mode.",
    )
    parser.add_argument(
        "--no-gap-repair",
        action="store_true",
        help="Disable internal gap scanning/repair (tail-fill still runs).",
    )
    parser.add_argument(
        "--no-snapshots",
        action="store_true",
        help="Skip live ticker/spread market_snapshots.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output JSON summary.",
    )
    parser.add_argument(
        "--tg-notify",
        action="store_true",
        help="Send a Telegram notification after each collection cycle.",
    )
    parser.add_argument(
        "--compress",
        action="store_true",
        help="Compress rows older than --hot-days into verified cold chunks and exit.",
    )
    parser.add_argument(
        "--decompress",
        action="store_true",
        help="Restore cold chunks back into hot tables with SHA256 verification and exit.",
    )
    parser.add_argument(
        "--hot-days",
        type=int,
        default=DEFAULT_HOT_RETENTION_DAYS,
        help=f"Hot retention window in days for --compress (default: {DEFAULT_HOT_RETENTION_DAYS}).",
    )
    parser.add_argument(
        "--codec",
        choices=("zlib", "lzma"),
        default="zlib",
        help="Compression codec for cold chunks (default: zlib).",
    )
    parser.add_argument(
        "--vacuum",
        action="store_true",
        help="Run WAL checkpoint + VACUUM after --compress or --decompress.",
    )
    parser.add_argument(
        "--delete-chunks",
        action="store_true",
        help="Delete restored cold chunks during --decompress.",
    )
    parser.add_argument(
        "--auto-compress-days",
        type=int,
        default=None,
        help="Automatically compress rows older than N days after each collection cycle.",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Local snapshot backup directory (enabled automatically if --rclone-remote is set).",
    )
    parser.add_argument(
        "--rclone-remote",
        default=None,
        help="Optional rclone remote path (e.g. gdrive:trading_auto_backups) to upload snapshots.",
    )
    parser.add_argument(
        "--backup-keep-days",
        type=int,
        default=DEFAULT_BACKUP_KEEP_DAYS,
        help=f"Days to retain local compressed snapshots (default: {DEFAULT_BACKUP_KEEP_DAYS}).",
    )
    parser.add_argument(
        "--backup-only",
        action="store_true",
        help="Run hot snapshot backup (and optional rclone upload) once and exit.",
    )
    args = parser.parse_args(argv)

    tfs = tuple(t.strip() for t in args.timeframes.split(",") if t.strip())
    asset_names = tuple(a.strip().upper() for a in args.assets.split(",") if a.strip())
    assets = DEFAULT_ASSETS
    if not args.status and not args.compress and not args.decompress and not args.backup_only:
        if not asset_names:
            print("ERROR: --assets must specify at least one asset.", file=sys.stderr)
            return 1
        bad_assets = [a for a in asset_names if a not in ASSET_PRESETS]
        if bad_assets:
            print(
                f"ERROR: Unsupported asset(s) {bad_assets}; expected subset of {sorted(ASSET_PRESETS)}",
                file=sys.stderr,
            )
            return 1
        assets = tuple(ASSET_PRESETS[a] for a in asset_names)
        if not tfs:
            print("ERROR: --timeframes must specify at least one timeframe.", file=sys.stderr)
            return 1
        bad_tfs = [t for t in tfs if t not in TF_MS]
        if bad_tfs:
            print(
                f"ERROR: Unsupported timeframe(s) {bad_tfs}; expected subset of {sorted(TF_MS)}",
                file=sys.stderr,
            )
            return 1

    with SOXLArchiveStore(args.db) as store:
        if args.seed_snapshot is not None:
            if not args.seed_snapshot.exists():
                print(f"ERROR: Snapshot file not found: {args.seed_snapshot}", file=sys.stderr)
                return 1
            imported = store.import_snapshot_file(args.seed_snapshot)
            if not args.json:
                print(f"Seeded {imported} rows from snapshot: {args.seed_snapshot}")

        if args.compress:
            res = store.compress_cold_data(
                hot_days=args.hot_days,
                codec=args.codec,
                vacuum=args.vacuum,
            )
            if args.json:
                print(json.dumps(res, ensure_ascii=False, indent=2))
            else:
                st = res["storage"]
                db_mb = round(int(st.get("db_size_bytes") or 0) / (1024 * 1024), 2)
                print(
                    f"Compressed {res['rows_archived']} rows into {res['chunks_written']} chunks "
                    f"(codec={res['codec']}, cutoff={res['cutoff_iso']}, vacuumed={res['vacuumed']}); "
                    f"hot={st['hot_rows']} cold={st['cold_rows']} ratio={st['compression_ratio']}x db={db_mb}MB"
                )
            return 0

        if args.decompress:
            res = store.decompress_cold_data(
                delete_chunks=args.delete_chunks,
                vacuum=args.vacuum,
            )
            if args.json:
                print(json.dumps(res, ensure_ascii=False, indent=2))
            else:
                st = res["storage"]
                print(
                    f"Restored {res['rows_restored']} rows from {res['chunks_restored']} chunks "
                    f"(chunks_deleted={res['chunks_deleted']}, vacuumed={res['vacuumed']}); "
                    f"hot={st['hot_rows']} cold={st['cold_rows']}"
                )
            return 0

        if args.status:
            cov = store.get_coverage_summary()
            if args.json:
                print(json.dumps(cov, ensure_ascii=False, indent=2))
            else:
                _print_status(cov)
            return 0

        collector = SOXLDataCollector(
            store,
            assets=assets,
            timeframes=tfs,
            initial_start_iso=args.initial_start,
            repair_internal_gaps=not args.no_gap_repair,
            include_market_snapshots=not args.no_snapshots,
            auto_compress_hot_days=args.auto_compress_days,
            compress_codec=args.codec,
        )

        def _maybe_notify(summary: Dict[str, Any]) -> None:
            if not args.tg_notify:
                return
            import asyncio as _asyncio
            from exbot.telegram import TelegramNotifier, load_telegram_config

            cfg = load_telegram_config()
            if cfg is None:
                return
            notifier = TelegramNotifier(cfg)
            status = str(summary.get("status") or "ok")
            details: Dict[str, Any] = {
                "status": status,
                "rows_upserted": summary.get("rows_upserted", 0),
                "gaps_filled": summary.get("gaps_filled", 0),
                "streams": f"{summary.get('succeeded_streams', 0)}/{summary.get('attempted_streams', 0)}",
            }
            if int(summary.get("error_count") or 0) > 0:
                details["error_count"] = summary.get("error_count")
            _asyncio.run(
                notifier.notify(
                    "data_collection" if status == "ok" else "reconcile_issues",
                    "SOXL/QQQ 数据归集完成" if status == "ok" else "SOXL/QQQ 数据归集部分异常",
                    details,
                )
            )

        def _run_backup() -> Dict[str, Any]:
            snapshot_target = args.db.parent / DEFAULT_SNAPSHOT_PATH.name
            try:
                store.export_snapshot_file(snapshot_target)
            except Exception as exc:
                print(f"[backup] warn: failed to refresh {snapshot_target.name} from sqlite: {exc}", file=sys.stderr)
            extra_dbs = [args.db.parent / "exbot_state.sqlite"]
            extra_files = [snapshot_target]
            return run_backup_pipeline(
                args.db,
                backup_dir=args.backup_dir,
                rclone_remote=args.rclone_remote,
                extra_sqlite_paths=extra_dbs,
                extra_files=extra_files,
                keep_days=args.backup_keep_days,
            )

        def _maybe_backup(summary: Dict[str, Any]) -> None:
            if args.backup_dir is None and not args.rclone_remote:
                return
            out_dir = Path(args.backup_dir) if args.backup_dir is not None else (args.db.parent / "backups")
            latest_primary = out_dir / "latest" / f"{args.db.stem}_latest.sqlite.gz"
            changed = int(summary.get("rows_upserted") or 0) + int(summary.get("gaps_filled") or 0)
            if changed == 0 and latest_primary.exists():
                summary["backup"] = {"ok": True, "skipped": "no_new_rows", "latest": str(latest_primary)}
                if not args.json:
                    print("[backup] skipped (no new rows; latest already up-to-date)", flush=True)
                return
            bk = _run_backup()
            summary["backup"] = bk
            if not args.json:
                files = [a["file"] for a in bk.get("archived") or []]
                remote = (bk.get("upload") or {}).get("remote") or "local-only"
                print(f"[backup] ok={bk['ok']} files={files} target={remote}", flush=True)
                for err in bk.get("errors") or []:
                    print(
                        f"  BACKUP ERROR {err.get('file', '')}: {err.get('error', '')}",
                        file=sys.stderr,
                    )

        if args.backup_only:
            bk = _run_backup()
            if args.json:
                print(json.dumps(bk, ensure_ascii=False, indent=2))
            else:
                files = [a["file"] for a in bk.get("archived") or []]
                remote = (bk.get("upload") or {}).get("remote") or "local-only"
                print(f"[backup] ok={bk['ok']} files={files} target={remote}")
                for err in bk.get("errors") or []:
                    print(
                        f"  BACKUP ERROR {err.get('file', '')}: {err.get('error', '')}",
                        file=sys.stderr,
                    )
            return 0 if bk["ok"] else 1

        if args.daemon and not args.once:
            stop_event = threading.Event()

            def _handle_sig(_signum: int, _frame: Any) -> None:
                stop_event.set()

            signal.signal(signal.SIGINT, _handle_sig)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, _handle_sig)

            def _on_cycle(res: Dict[str, Any]) -> None:
                _maybe_backup(res)
                if args.json:
                    print(json.dumps(res, ensure_ascii=False), flush=True)
                else:
                    _print_summary(res)
                _maybe_notify(res)

            collector.run_daemon(
                interval_seconds=args.interval_seconds,
                align_to_interval=not args.no_align,
                stop_event=stop_event,
                on_cycle=_on_cycle,
            )
            return 0

        res = collector.collect_once(mode="once")
        _maybe_backup(res)
        _maybe_notify(res)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            _print_summary(res)
        return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
