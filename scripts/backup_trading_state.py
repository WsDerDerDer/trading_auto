#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""核心交易状态库加密热备脚本（P1-04）。

使用 Python 标准库 ``sqlite3.Connection.backup()`` 对在线 WAL 模式 SQLite 数据库执行
热备份，并进行 ``PRAGMA integrity_check`` 校验；同时打包 ``state/**/*.json``，支持可选
``age`` 加密（``--age-recipient``）、``rclone`` 异地归档（``--rclone-remote``）与按天
滚动清理历史快照（``--retain-days``）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("exbot.backup")

BACKUP_PREFIX = "exbot_backup_"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hot_backup_sqlite(src_path: Path, dst_path: Path, *, timeout_sec: float = 30.0) -> Dict[str, Any]:
    """使用 ``sqlite3.Connection.backup()`` 执行在线热备并校验 ``PRAGMA integrity_check``。"""
    src_resolved = Path(src_path).resolve()
    if not src_resolved.is_file():
        raise FileNotFoundError(f"SQLite 源文件不存在: {src_resolved}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    src_conn: Optional[sqlite3.Connection] = None
    dst_conn: Optional[sqlite3.Connection] = None
    try:
        src_conn = sqlite3.connect(
            f"file:{src_resolved}?mode=ro",
            uri=True,
            timeout=timeout_sec,
        )
        dst_conn = sqlite3.connect(str(dst_path), timeout=timeout_sec)
        src_conn.backup(dst_conn)
    finally:
        if src_conn is not None:
            src_conn.close()
        if dst_conn is not None:
            dst_conn.close()

    # 校验备份副本完整性
    verify_conn = sqlite3.connect(str(dst_path), timeout=timeout_sec)
    try:
        rows = verify_conn.execute("PRAGMA integrity_check").fetchall()
    finally:
        verify_conn.close()

    integrity_ok = len(rows) == 1 and str(rows[0][0]).strip().lower() == "ok"
    if not integrity_ok:
        raise RuntimeError(
            f"SQLite 热备完整性校验失败 ({src_resolved} -> {dst_path}): {rows!r}"
        )

    return {
        "source": str(src_resolved),
        "filename": dst_path.name,
        "size_bytes": dst_path.stat().st_size,
        "sha256": _sha256_file(dst_path),
        "integrity_check": "ok",
    }


def collect_state_json_files(state_dir: Path, dst_json_dir: Path) -> List[Dict[str, Any]]:
    """收集 ``state_dir`` 下所有 ``*.json`` 文件（保留相对子目录结构）至暂存目录。"""
    collected: List[Dict[str, Any]] = []
    if not state_dir.is_dir():
        return collected
    resolved_root = state_dir.resolve()
    for src_file in sorted(resolved_root.rglob("*.json")):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(resolved_root)
        target = dst_json_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, target)
        collected.append(
            {
                "relative_path": str(rel),
                "size_bytes": target.stat().st_size,
                "sha256": _sha256_file(target),
            }
        )
    return collected


def prune_old_backups(
    output_dir: Path,
    *,
    retain_days: int = 30,
    now_ts: Optional[float] = None,
) -> List[str]:
    """清理 ``output_dir`` 中超过 ``retain_days`` 天的历史 ``exbot_backup_*`` 快照。"""
    if retain_days < 0 or not output_dir.is_dir():
        return []
    now = time.time() if now_ts is None else float(now_ts)
    cutoff = now - (float(retain_days) * 86400.0)
    removed: List[str] = []
    for item in sorted(output_dir.iterdir()):
        if not item.is_file():
            continue
        if not item.name.startswith(BACKUP_PREFIX):
            continue
        if not (item.name.endswith(".tar.gz") or item.name.endswith(".tar.gz.age")):
            continue
        try:
            if item.stat().st_mtime < cutoff:
                item.unlink()
                removed.append(str(item))
        except OSError as exc:
            logger.warning("清理旧快照失败 (%s): %s", item, exc)
    return removed


def create_backup_bundle(
    *,
    state_db: Optional[Path] = None,
    telemetry_db: Optional[Path] = None,
    audit_db: Optional[Path] = None,
    state_dir: Optional[Path] = None,
    output_dir: Path,
    age_recipient: Optional[str] = None,
    rclone_remote: Optional[str] = None,
    retain_days: int = 30,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """执行一次完整的 SQLite 热备、JSON 打包、可选加密/异地同步与滚动清理。"""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ts_dt = now_utc if now_utc is not None else datetime.now(timezone.utc)
    stamp = ts_dt.strftime("%Y%m%dT%H%M%SZ")

    db_specs = [
        ("exbot_state.sqlite", state_db),
        ("telemetry.db", telemetry_db),
        ("self_audit.db", audit_db),
    ]

    db_results: List[Dict[str, Any]] = []
    skipped_dbs: List[str] = []
    json_results: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix=".exbot_backup_stage_", dir=str(output_dir)) as stage_str:
        stage_dir = Path(stage_str)
        db_stage = stage_dir / "db"
        json_stage = stage_dir / "json"
        db_stage.mkdir(parents=True, exist_ok=True)
        json_stage.mkdir(parents=True, exist_ok=True)

        for canonical_name, db_path in db_specs:
            if db_path is None:
                continue
            p = Path(db_path)
            if not p.is_file():
                skipped_dbs.append(str(p))
                logger.info("跳过不存在的 SQLite 文件: %s", p)
                continue
            info = hot_backup_sqlite(p, db_stage / canonical_name)
            db_results.append(info)

        if state_dir is not None:
            json_results = collect_state_json_files(Path(state_dir), json_stage)

        manifest = {
            "created_at_utc": ts_dt.isoformat(),
            "databases": db_results,
            "skipped_databases": skipped_dbs,
            "json_files": json_results,
        }
        manifest_path = stage_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        tar_path = output_dir / f"{BACKUP_PREFIX}{stamp}.tar.gz"
        tmp_tar = output_dir / f".{tar_path.name}.tmp"
        try:
            with tarfile.open(tmp_tar, "w:gz") as tf:
                tf.add(manifest_path, arcname="manifest.json")
                for f in sorted(db_stage.rglob("*")):
                    if f.is_file():
                        tf.add(f, arcname=f"db/{f.relative_to(db_stage)}")
                for f in sorted(json_stage.rglob("*")):
                    if f.is_file():
                        tf.add(f, arcname=f"json/{f.relative_to(json_stage)}")
            os.replace(tmp_tar, tar_path)
        except BaseException:
            if tmp_tar.exists():
                tmp_tar.unlink(missing_ok=True)
            raise

    final_path = tar_path
    encrypted = False
    eff_age = (age_recipient or os.environ.get("EXBOT_BACKUP_AGE_RECIPIENT") or "").strip()
    if eff_age:
        age_out = Path(f"{tar_path}.age")
        subprocess.run(
            ["age", "-r", eff_age, "-o", str(age_out), str(tar_path)],
            check=True,
        )
        tar_path.unlink(missing_ok=True)
        final_path = age_out
        encrypted = True

    rclone_synced = False
    eff_rclone = (rclone_remote or os.environ.get("EXBOT_BACKUP_RCLONE_REMOTE") or "").strip()
    if eff_rclone:
        subprocess.run(
            ["rclone", "copy", str(final_path), eff_rclone],
            check=True,
        )
        rclone_synced = True

    pruned = prune_old_backups(
        output_dir,
        retain_days=retain_days,
        now_ts=ts_dt.timestamp(),
    )

    return {
        "status": "ok",
        "created_at_utc": ts_dt.isoformat(),
        "archive_path": str(final_path),
        "archive_size_bytes": final_path.stat().st_size,
        "archive_sha256": _sha256_file(final_path),
        "encrypted": encrypted,
        "rclone_synced": rclone_synced,
        "databases": db_results,
        "skipped_databases": skipped_dbs,
        "json_files_count": len(json_results),
        "pruned_files": pruned,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="exbot 核心交易状态库（exbot_state/telemetry/self_audit + state/*.json）热备与加密归档"
    )
    p.add_argument(
        "--state-db",
        default="/opt/trading_auto/data/exbot_state.sqlite",
        help="主交易状态 SQLite 路径",
    )
    p.add_argument(
        "--telemetry-db",
        default="/opt/trading_auto/state/telemetry.db",
        help="遥测 SQLite 路径",
    )
    p.add_argument(
        "--audit-db",
        default="/opt/trading_auto/state/self_audit.db",
        help="自审计 SQLite 路径",
    )
    p.add_argument(
        "--state-dir",
        default="/opt/trading_auto/state",
        help="状态 JSON 目录（打包其下所有 *.json）",
    )
    p.add_argument(
        "--output-dir",
        default="/opt/trading_auto/backups",
        help="本地备份快照输出目录",
    )
    p.add_argument(
        "--age-recipient",
        default=None,
        help="可选：age 公钥接收方（也可通过环境变量 EXBOT_BACKUP_AGE_RECIPIENT 指定）",
    )
    p.add_argument(
        "--rclone-remote",
        default=None,
        help="可选：rclone 异地目标路径（如 s3:exbot-backups/prod，也可通过 EXBOT_BACKUP_RCLONE_REMOTE 指定）",
    )
    p.add_argument(
        "--retain-days",
        type=int,
        default=30,
        help="本地滚动保留天数（默认 30 天）",
    )
    p.add_argument("--json", action="store_true", help="以单行 JSON 输出备份摘要")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    args = _build_parser().parse_args(argv)
    summary = create_backup_bundle(
        state_db=Path(args.state_db) if args.state_db else None,
        telemetry_db=Path(args.telemetry_db) if args.telemetry_db else None,
        audit_db=Path(args.audit_db) if args.audit_db else None,
        state_dir=Path(args.state_dir) if args.state_dir else None,
        output_dir=Path(args.output_dir),
        age_recipient=args.age_recipient,
        rclone_remote=args.rclone_remote,
        retain_days=int(args.retain_days),
    )
    if args.json:
        sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(
            f"Backup complete: {summary['archive_path']} "
            f"(dbs={len(summary['databases'])}, json={summary['json_files_count']}, "
            f"encrypted={summary['encrypted']}, rclone={summary['rclone_synced']}, "
            f"pruned={len(summary['pruned_files'])})\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
