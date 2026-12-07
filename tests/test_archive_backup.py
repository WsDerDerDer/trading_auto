# -*- coding: utf-8 -*-
"""Tests for SQLite hot backup and rclone upload integration."""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import collect_market_data  # noqa: E402
from strategies.archive_backup import (  # noqa: E402
    backup_sqlite_file,
    prune_old_backups,
    run_backup_pipeline,
    upload_via_rclone,
)


def _init_wal_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT)")
    conn.execute("INSERT INTO t (val) VALUES ('row_committed')")
    conn.commit()
    conn.execute("INSERT INTO t (val) VALUES ('row_in_wal')")
    conn.commit()
    return conn


def test_backup_sqlite_wal_consistency(tmp_path: Path) -> None:
    src_db = tmp_path / "live.sqlite"
    dst_db = tmp_path / "snap.sqlite"
    conn = _init_wal_db(src_db)
    try:
        backup_sqlite_file(src_db, dst_db)
    finally:
        conn.close()

    check = sqlite3.connect(str(dst_db))
    try:
        integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
        rows = [r[0] for r in check.execute("SELECT val FROM t ORDER BY id").fetchall()]
    finally:
        check.close()

    assert integrity == "ok"
    assert rows == ["row_committed", "row_in_wal"]


def test_run_backup_pipeline_latest_and_safe_prune(tmp_path: Path) -> None:
    db_path = tmp_path / "market_archive.sqlite"
    extra_db = tmp_path / "exbot_state.sqlite"
    snap_json = tmp_path / "soxl_usdt_fut_snapshot.json"
    backup_dir = tmp_path / "backups"
    daily_dir = backup_dir / "daily"
    daily_dir.mkdir(parents=True)

    c1 = _init_wal_db(db_path)
    c1.close()
    c2 = _init_wal_db(extra_db)
    c2.close()
    snap_json.write_text('{"ok": true}', encoding="utf-8")

    old_file = daily_dir / "market_archive_20261001.sqlite.gz"
    old_file.write_bytes(b"old")
    now = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)
    old_ts = now.timestamp() - 10 * 86400.0
    os.utime(old_file, (old_ts, old_ts))

    calls = []

    def fake_rclone(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    res = run_backup_pipeline(
        db_path,
        backup_dir=backup_dir,
        rclone_remote="gdrive:trading_auto_backups",
        extra_sqlite_paths=[extra_db],
        extra_files=[snap_json],
        keep_days=3,
        rclone_runner=fake_rclone,
        now_utc=now,
    )

    assert res["ok"] is True
    assert res["pruned_count"] >= 1
    assert res["remote_pruned"] is True
    assert not old_file.exists()

    archived_names = {a["file"] for a in res["archived"]}
    assert archived_names == {
        "market_archive_latest.sqlite.gz",
        "exbot_state_latest.sqlite.gz",
        "soxl_usdt_fut_snapshot_latest.json.gz",
    }
    latest_dir = backup_dir / "latest"
    assert (latest_dir / "market_archive_latest.sqlite.gz").exists()
    assert (daily_dir / "market_archive_20261207.sqlite.gz").exists()

    copy_calls = [c for c in calls if c[0:2] == ["rclone", "copy"]]
    delete_calls = [c for c in calls if c[0:2] == ["rclone", "delete"]]
    assert len(copy_calls) == 6  # 3 latest + 3 daily
    assert len(delete_calls) == 1
    assert delete_calls[0] == ["rclone", "delete", "gdrive:trading_auto_backups/daily", "--min-age", "3d"]

    # Verify gzipped SQLite decompresses cleanly with full rows intact
    extracted = tmp_path / "extracted.sqlite"
    with gzip.open(latest_dir / "market_archive_latest.sqlite.gz", "rb") as f_in:
        extracted.write_bytes(f_in.read())
    chk = sqlite3.connect(str(extracted))
    assert chk.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    rows = [r[0] for r in chk.execute("SELECT val FROM t ORDER BY id").fetchall()]
    chk.close()
    assert rows == ["row_committed", "row_in_wal"]


def test_failed_upload_never_prunes_existing_backups(tmp_path: Path) -> None:
    db_path = tmp_path / "market_archive.sqlite"
    backup_dir = tmp_path / "backups"
    daily_dir = backup_dir / "daily"
    daily_dir.mkdir(parents=True)
    c1 = _init_wal_db(db_path)
    c1.close()

    old_file = daily_dir / "market_archive_20261001.sqlite.gz"
    old_file.write_bytes(b"old")
    now = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)
    old_ts = now.timestamp() - 10 * 86400.0
    os.utime(old_file, (old_ts, old_ts))

    def fail_rclone(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="network error")

    res = run_backup_pipeline(
        db_path,
        backup_dir=backup_dir,
        rclone_remote="gdrive:trading_auto_backups",
        keep_days=3,
        rclone_runner=fail_rclone,
        now_utc=now,
    )

    assert res["ok"] is False
    assert res["remote_pruned"] is False
    assert res["pruned_count"] == 0
    assert old_file.exists()


def test_upload_via_rclone_handles_missing_and_error(tmp_path: Path) -> None:
    f = tmp_path / "a.gz"
    f.write_bytes(b"123")

    def missing_runner(cmd, **kwargs):
        raise FileNotFoundError("rclone")

    res1 = upload_via_rclone([f], "gdrive:bk", runner=missing_runner)
    assert res1["ok"] is False
    assert "rclone_not_found" in res1["errors"][0]["error"]

    def fail_runner(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="auth expired")

    res2 = upload_via_rclone([f], "gdrive:bk", runner=fail_runner)
    assert res2["ok"] is False
    assert res2["errors"][0]["error"] == "auth expired"


def test_prune_old_backups_never_deletes_latest(tmp_path: Path) -> None:
    latest = tmp_path / "market_archive_latest.sqlite.gz"
    latest.write_bytes(b"x")
    old_ts = 1000.0
    os.utime(latest, (old_ts, old_ts))
    assert prune_old_backups(tmp_path, keep_days=1, now_ts=1000.0 + 10 * 86400.0) == []
    assert latest.exists()


def test_cli_backup_only_json(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "market_archive.sqlite"
    c = _init_wal_db(db_path)
    c.close()
    bk_dir = tmp_path / "bk"

    rc = collect_market_data.main(
        ["--db", str(db_path), "--backup-only", "--backup-dir", str(bk_dir), "--json"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert len(out["archived"]) == 1
    assert out["archived"][0]["file"] == "market_archive_latest.sqlite.gz"
    assert (bk_dir / "latest" / "market_archive_latest.sqlite.gz").exists()
