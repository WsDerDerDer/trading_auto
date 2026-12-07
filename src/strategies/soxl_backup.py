# -*- coding: utf-8 -*-
"""SOXL 采集数据一致性热备与 rclone 云端上传工具。"""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence


DEFAULT_BACKUP_KEEP_DAYS = 14
DEFAULT_RCLONE_TIMEOUT_SEC = 180


def backup_sqlite_file(src_db: Path, dst_db: Path) -> None:
    """使用 SQLite 在线 backup API 生成一致性快照，避免 WAL/锁冲突。"""
    src = Path(src_db)
    dst = Path(dst_db)
    if not src.exists():
        raise FileNotFoundError(f"Source SQLite DB not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp")
    if tmp_dst.exists():
        tmp_dst.unlink()

    src_uri = f"file:{src.resolve().as_posix()}?mode=ro"
    src_conn = sqlite3.connect(src_uri, uri=True, timeout=30.0)
    try:
        dst_conn = sqlite3.connect(str(tmp_dst), timeout=30.0)
        try:
            src_conn.backup(dst_conn)
            dst_conn.commit()
        finally:
            dst_conn.close()
    finally:
        src_conn.close()

    os.replace(tmp_dst, dst)


def gzip_file(src_path: Path, dst_gz_path: Path) -> int:
    """将源文件原子压缩为 .gz，返回压缩后字节数。"""
    src = Path(src_path)
    dst = Path(dst_gz_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = dst.with_name(f".{dst.name}.tmp")
    if tmp_gz.exists():
        tmp_gz.unlink()

    with open(src, "rb") as f_in, gzip.open(tmp_gz, "wb", compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out, length=1024 * 1024)

    os.replace(tmp_gz, dst)
    return dst.stat().st_size


def prune_old_backups(
    backup_dir: Path,
    keep_days: int,
    *,
    now_ts: Optional[float] = None,
    prefixes: Sequence[str] = (),
) -> List[Path]:
    """清理 backup_dir 下超过 keep_days 天的 .gz 历史快照。"""
    if keep_days <= 0 or not backup_dir.exists():
        return []
    cutoff_ts = (now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()) - (
        keep_days * 86400.0
    )
    removed: List[Path] = []
    for item in backup_dir.iterdir():
        if not item.is_file() or not item.name.endswith(".gz"):
            continue
        if prefixes and not any(item.name.startswith(p) for p in prefixes):
            continue
        if item.stat().st_mtime < cutoff_ts:
            item.unlink()
            removed.append(item)
    return removed


def upload_via_rclone(
    local_files: Iterable[Path],
    remote: str,
    *,
    rclone_bin: str = "rclone",
    timeout_sec: int = DEFAULT_RCLONE_TIMEOUT_SEC,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> Dict[str, Any]:
    """通过 rclone copy 将快照文件上传至远端目录；失败不抛异常。"""
    files = [Path(p) for p in local_files if Path(p).exists()]
    if not files:
        return {"ok": True, "uploaded": [], "errors": [], "skipped": "no_files"}

    exec_fn = runner or subprocess.run
    target = remote.rstrip("/")
    uploaded: List[str] = []
    errors: List[Dict[str, str]] = []

    for path in files:
        cmd = [rclone_bin, "copy", str(path), target, "--transfers", "2"]
        try:
            proc = exec_fn(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            if proc.returncode == 0:
                uploaded.append(path.name)
            else:
                msg = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
                errors.append({"file": path.name, "error": msg})
        except FileNotFoundError:
            errors.append({"file": path.name, "error": f"rclone_not_found: {rclone_bin}"})
            break
        except subprocess.TimeoutExpired:
            errors.append({"file": path.name, "error": f"rclone_timeout_{timeout_sec}s"})
        except Exception as exc:  # pragma: no cover - defensive
            errors.append({"file": path.name, "error": str(exc)})

    return {
        "ok": len(errors) == 0,
        "remote": target,
        "uploaded": uploaded,
        "errors": errors,
    }


def run_backup_pipeline(
    db_path: Path,
    *,
    backup_dir: Optional[Path] = None,
    rclone_remote: Optional[str] = None,
    extra_sqlite_paths: Sequence[Path] = (),
    extra_files: Sequence[Path] = (),
    keep_days: int = DEFAULT_BACKUP_KEEP_DAYS,
    rclone_bin: str = "rclone",
    rclone_runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """执行：SQLite 热备快照 → gzip 压缩 → 清理本地超期快照 → 可选 rclone 上传。"""
    ts = now_utc or datetime.now(timezone.utc)
    date_tag = ts.strftime("%Y%m%d")
    resolved_db = Path(db_path)
    out_dir = Path(backup_dir) if backup_dir is not None else (resolved_db.parent / "backups")
    out_dir.mkdir(parents=True, exist_ok=True)

    archived: List[Dict[str, Any]] = []
    archive_paths: List[Path] = []
    errors: List[Dict[str, str]] = []
    prefixes: List[str] = []

    sqlite_targets = [resolved_db, *[Path(p) for p in extra_sqlite_paths]]
    for idx, src_db in enumerate(sqlite_targets):
        if not src_db.exists():
            if idx == 0:
                errors.append({"file": str(src_db), "error": "primary_db_not_found"})
            continue
        stem = src_db.stem
        prefixes.append(f"{stem}_")
        raw_snap = out_dir / f".{stem}_{date_tag}.sqlite.snap"
        gz_path = out_dir / f"{stem}_{date_tag}.sqlite.gz"
        try:
            backup_sqlite_file(src_db, raw_snap)
            gz_bytes = gzip_file(raw_snap, gz_path)
            archived.append({"file": gz_path.name, "bytes": gz_bytes, "kind": "sqlite"})
            archive_paths.append(gz_path)
        except Exception as exc:
            errors.append({"file": src_db.name, "error": str(exc)})
        finally:
            if raw_snap.exists():
                raw_snap.unlink()

    for extra in extra_files:
        src_file = Path(extra)
        if not src_file.exists():
            continue
        stem = src_file.stem
        suffix = src_file.suffix
        prefixes.append(f"{stem}_")
        gz_path = out_dir / f"{stem}_{date_tag}{suffix}.gz"
        try:
            gz_bytes = gzip_file(src_file, gz_path)
            archived.append({"file": gz_path.name, "bytes": gz_bytes, "kind": "file"})
            archive_paths.append(gz_path)
        except Exception as exc:
            errors.append({"file": src_file.name, "error": str(exc)})

    pruned = prune_old_backups(
        out_dir,
        keep_days,
        now_ts=ts.timestamp(),
        prefixes=tuple(prefixes),
    )

    upload_res: Optional[Dict[str, Any]] = None
    if rclone_remote:
        upload_res = upload_via_rclone(
            archive_paths,
            rclone_remote,
            rclone_bin=rclone_bin,
            runner=rclone_runner,
        )
        if not upload_res.get("ok"):
            errors.extend(upload_res.get("errors") or [])

    return {
        "ok": len(errors) == 0,
        "date_tag": date_tag,
        "backup_dir": str(out_dir),
        "archived": archived,
        "pruned_count": len(pruned),
        "upload": upload_res,
        "errors": errors,
    }
