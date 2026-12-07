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


DEFAULT_BACKUP_KEEP_DAYS = 3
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
    """清理 backup_dir 下超过 keep_days 天的日期归档 .gz 文件（永不删除 *_latest.*）。"""
    if keep_days <= 0 or not backup_dir.exists():
        return []
    cutoff_ts = (now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()) - (
        keep_days * 86400.0
    )
    removed: List[Path] = []
    for item in backup_dir.iterdir():
        if not item.is_file() or not item.name.endswith(".gz"):
            continue
        if "_latest." in item.name:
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


def prune_remote_via_rclone(
    remote_daily: str,
    keep_days: int,
    *,
    rclone_bin: str = "rclone",
    timeout_sec: int = DEFAULT_RCLONE_TIMEOUT_SEC,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> Dict[str, Any]:
    """清理云端 daily 子目录下超过 keep_days 天的旧日期快照。"""
    if keep_days <= 0:
        return {"ok": True, "skipped": "keep_days_disabled"}
    exec_fn = runner or subprocess.run
    cmd = [rclone_bin, "delete", remote_daily.rstrip("/"), "--min-age", f"{keep_days}d"]
    try:
        proc = exec_fn(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode == 0:
            return {"ok": True, "remote": remote_daily}
        msg = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
        return {"ok": False, "remote": remote_daily, "error": msg}
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "remote": remote_daily, "error": str(exc)}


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
    """执行：SQLite 热备 → latest 固定快照 + 可选 daily 滚动副本 → 仅在上传成功后清理超期旧副本。"""
    ts = now_utc or datetime.now(timezone.utc)
    date_tag = ts.strftime("%Y%m%d")
    resolved_db = Path(db_path)
    out_dir = Path(backup_dir) if backup_dir is not None else (resolved_db.parent / "backups")
    latest_dir = out_dir / "latest"
    daily_dir = out_dir / "daily"
    latest_dir.mkdir(parents=True, exist_ok=True)
    if keep_days > 0:
        daily_dir.mkdir(parents=True, exist_ok=True)

    archived: List[Dict[str, Any]] = []
    latest_paths: List[Path] = []
    daily_paths: List[Path] = []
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
        raw_snap = latest_dir / f".{stem}.sqlite.snap"
        latest_gz = latest_dir / f"{stem}_latest.sqlite.gz"
        try:
            backup_sqlite_file(src_db, raw_snap)
            gz_bytes = gzip_file(raw_snap, latest_gz)
            archived.append({"file": latest_gz.name, "bytes": gz_bytes, "kind": "sqlite"})
            latest_paths.append(latest_gz)
            if keep_days > 0:
                daily_gz = daily_dir / f"{stem}_{date_tag}.sqlite.gz"
                tmp_daily = daily_dir / f".{daily_gz.name}.tmp"
                shutil.copy2(latest_gz, tmp_daily)
                os.replace(tmp_daily, daily_gz)
                daily_paths.append(daily_gz)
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
        latest_gz = latest_dir / f"{stem}_latest{suffix}.gz"
        try:
            gz_bytes = gzip_file(src_file, latest_gz)
            archived.append({"file": latest_gz.name, "bytes": gz_bytes, "kind": "file"})
            latest_paths.append(latest_gz)
            if keep_days > 0:
                daily_gz = daily_dir / f"{stem}_{date_tag}{suffix}.gz"
                tmp_daily = daily_dir / f".{daily_gz.name}.tmp"
                shutil.copy2(latest_gz, tmp_daily)
                os.replace(tmp_daily, daily_gz)
                daily_paths.append(daily_gz)
        except Exception as exc:
            errors.append({"file": src_file.name, "error": str(exc)})

    upload_res: Optional[Dict[str, Any]] = None
    remote_pruned = False
    if rclone_remote:
        base_remote = rclone_remote.rstrip("/")
        latest_upload = upload_via_rclone(
            latest_paths,
            f"{base_remote}/latest",
            rclone_bin=rclone_bin,
            runner=rclone_runner,
        )
        daily_upload = (
            upload_via_rclone(
                daily_paths,
                f"{base_remote}/daily",
                rclone_bin=rclone_bin,
                runner=rclone_runner,
            )
            if keep_days > 0 and daily_paths
            else {"ok": True, "uploaded": [], "errors": []}
        )
        upload_ok = bool(latest_upload.get("ok")) and bool(daily_upload.get("ok"))
        upload_res = {
            "ok": upload_ok,
            "remote": base_remote,
            "latest": latest_upload,
            "daily": daily_upload,
            "uploaded": list(latest_upload.get("uploaded") or []),
            "errors": [*(latest_upload.get("errors") or []), *(daily_upload.get("errors") or [])],
        }
        if not upload_ok:
            errors.extend(upload_res["errors"])
        elif keep_days > 0:
            # 仅当本轮 latest + daily 上传全部成功后，才清理云端超期冗余副本
            prune_res = prune_remote_via_rclone(
                f"{base_remote}/daily",
                keep_days,
                rclone_bin=rclone_bin,
                runner=rclone_runner,
            )
            remote_pruned = bool(prune_res.get("ok"))

    # 本地也仅在无错误（latest 已确认落盘且若配了远端也已上传成功）时清理超期旧副本
    pruned: List[Path] = []
    if len(errors) == 0:
        pruned = prune_old_backups(
            daily_dir,
            keep_days,
            now_ts=ts.timestamp(),
            prefixes=tuple(prefixes),
        )
        # 顺手清理旧版根目录遗留的散落日期文件（仅在 latest 已存在时）
        if latest_paths:
            pruned.extend(
                prune_old_backups(
                    out_dir,
                    0 if keep_days <= 0 else 1,
                    now_ts=ts.timestamp() + 86400.0,
                    prefixes=tuple(prefixes),
                )
            )

    return {
        "ok": len(errors) == 0,
        "date_tag": date_tag,
        "backup_dir": str(out_dir),
        "latest_dir": str(latest_dir),
        "archived": archived,
        "pruned_count": len(pruned),
        "remote_pruned": remote_pruned,
        "upload": upload_res,
        "errors": errors,
    }
