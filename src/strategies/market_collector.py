# -*- coding: utf-8 -*-
"""SOXL 定时数据归集器（SQLite 持久化 + 断档自动补全）。

数据口径：
- K 线：仅使用 Binance USD-M 永续 ``SOXL/USDT:USDT``（只存已收盘 ``closed=True`` bar）。
- 特色数据（双所）：
  - Binance Futures ``SOXL/USDT:USDT``：资金费率历史、持仓量（OI）、多空比
    （global_account_ratio / top_account_ratio / top_position_ratio）、主动买卖比（taker_buy_sell）。
  - OKX Futures ``SOXL-USDT-SWAP``：资金费率历史、持仓量（OI）、多空比
    （contract_account_ratio / top_trader_account_ratio / coin_wide_account_ratio）、主动买卖比（taker_buy_sell）。
  - 实时盘口/基差快照（best-effort）：Binance ``SOXL/USDT:USDT``、OKX ``SOXL-USDT-SWAP``、OKX 现货 ``XSOXL-USDT``。

断档自动补全策略：
1. 增量追尾（tail-fill）：每次采集查询库中各序列最大时间戳 ``last_ts``，从 ``last_ts - step_ms``
   分页拉取至 ``now_ms``（受交易所历史保留窗口限制时自动钳位到可用边界）。无论中断几小时还是几天，
   重启后首次运行即可自动补齐断档期间的所有数据。
2. 内部空洞扫描（gap-repair）：扫描保留窗口内已存时间戳序列中的连续缺口 ``(prev_ts, next_ts)``，
   自动发起分段补拉；若交易所确实无该时段数据，则在本进程内记忆该空洞避免重复无效请求。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import heapq
import inspect
import json
import lzma
import os
from pathlib import Path
import concurrent.futures
import logging
import math
import sqlite3
import threading

logger = logging.getLogger(__name__)
import threading
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple
import zlib

from exdata import api as exdata_api
from exdata import errors as exdata_errors
from exdata import exchanges as exdata_exchanges
from exdata.transport import request_json

BINANCE_EXCHANGE = "binance"
OKX_EXCHANGE = "okx"
BINANCE_SYMBOL = "SOXL/USDT:USDT"
BINANCE_NATIVE_SYMBOL = "SOXLUSDT"
OKX_FUT_SYMBOL = "SOXL-USDT-SWAP"
OKX_SPOT_SYMBOL = "XSOXL-USDT"


@dataclass(frozen=True)
class CollectorAssetSpec:
    """单个标在双所的合约与现货符号映射。"""

    name: str
    binance_symbol: str
    binance_native_symbol: str
    okx_fut_symbol: str
    okx_spot_symbol: str


SOXL_ASSET = CollectorAssetSpec(
    name="SOXL",
    binance_symbol=BINANCE_SYMBOL,
    binance_native_symbol=BINANCE_NATIVE_SYMBOL,
    okx_fut_symbol=OKX_FUT_SYMBOL,
    okx_spot_symbol=OKX_SPOT_SYMBOL,
)
QQQ_ASSET = CollectorAssetSpec(
    name="QQQ",
    binance_symbol="QQQ/USDT:USDT",
    binance_native_symbol="QQQUSDT",
    okx_fut_symbol="QQQ-USDT-SWAP",
    okx_spot_symbol="XQQQ-USDT",
)
DEFAULT_ASSETS: Tuple[CollectorAssetSpec, ...] = (SOXL_ASSET, QQQ_ASSET)
ASSET_PRESETS: Dict[str, CollectorAssetSpec] = {
    "SOXL": SOXL_ASSET,
    "QQQ": QQQ_ASSET,
}

DEFAULT_TIMEFRAMES: Tuple[str, ...] = ("5m", "30m", "1h", "4h")
TF_MS: Dict[str, int] = {
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}
HOUR_MS = 3_600_000
DAY_MS = 86_400_000

# Binance /futures/data/* retains ~30 days rolling window.
BINANCE_DERIV_RETENTION_MS = int(29.9 * DAY_MS)
# OKX rubik endpoints typically retain ~30-90 days; cap initial backfill cleanly.
OKX_DERIV_RETENTION_MS = int(90 * DAY_MS)
DEFAULT_INITIAL_START_ISO = "2026-06-01T00:00:00Z"
DEFAULT_ARCHIVE_DB_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "market_archive.sqlite"
)

BINANCE_LS_SERIES: Tuple[str, ...] = (
    "global_account_ratio",
    "top_account_ratio",
    "top_position_ratio",
)
OKX_LS_SERIES: Tuple[str, ...] = (
    "contract_account_ratio",
    "top_trader_account_ratio",
    "coin_wide_account_ratio",
)

_BINANCE_DERIV_ENDPOINTS: Dict[str, str] = {
    "open_interest": "/futures/data/openInterestHist",
    "global_account_ratio": "/futures/data/globalLongShortAccountRatio",
    "top_account_ratio": "/futures/data/topLongShortAccountRatio",
    "top_position_ratio": "/futures/data/topLongShortPositionRatio",
    "taker_buy_sell": "/futures/data/takerlongshortRatio",
}

_OKX_RUBIK_LS_ENDPOINTS: Dict[str, Tuple[str, str, bool]] = {
    # series_name: (path, kind, supports_limit)
    "contract_account_ratio": (
        "/api/v5/rubik/stat/contracts/long-short-account-ratio-contract",
        "ratio",
        True,
    ),
    "top_trader_account_ratio": (
        "/api/v5/rubik/stat/contracts/long-short-account-ratio-contract-top-trader",
        "ratio",
        True,
    ),
    "coin_wide_account_ratio": (
        "/api/v5/rubik/stat/contracts/long-short-account-ratio",
        "ratio",
        False,
    ),
    "taker_buy_sell": (
        "/api/v5/rubik/stat/taker-volume-contract",
        "taker",
        True,
    ),
}

_OKX_PERIOD = {
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1H",
    "2h": "2H",
    "4h": "4H",
    "6h": "6H",
    "12h": "12H",
    "1d": "1D",
}


def ms_to_iso(ms: Optional[int]) -> Optional[str]:
    if ms is None:
        return None
    return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def parse_utc_ms(val: Any) -> int:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return int(val)
    ms = exdata_exchanges.parse_time_ms(val)
    if ms is None:
        raise ValueError(f"Cannot parse UTC timestamp: {val!r}")
    return int(ms)


def _is_http_400_error(exc: Exception) -> bool:
    if isinstance(exc, exdata_errors.ExDataError):
        detail = getattr(exc, "detail", {}) or {}
        if detail.get("status") == 400:
            return True
        if "HTTP 400" in str(exc):
            return True
    return False


_COLD_CHUNK_SPAN_MS = 7 * DAY_MS
DEFAULT_HOT_RETENTION_DAYS = 14
_SUPPORTED_CODECS: Tuple[str, ...] = ("zlib", "lzma")

_ARCHIVE_TABLE_SPECS: Dict[str, Dict[str, Any]] = {
    "klines": {
        "key_cols": ("exchange", "symbol", "timeframe"),
        "all_cols": (
            "exchange",
            "symbol",
            "timeframe",
            "ts",
            "datetime",
            "open",
            "high",
            "low",
            "close",
            "base_volume",
            "quote_volume",
            "taker_buy_base_volume",
            "taker_buy_quote_volume",
            "closed",
            "collected_ts",
        ),
    },
    "funding_rates": {
        "key_cols": ("exchange", "symbol"),
        "all_cols": (
            "exchange",
            "symbol",
            "ts",
            "datetime",
            "funding_rate",
            "mark_price",
            "funding_interval_hours",
            "collected_ts",
        ),
    },
    "open_interest": {
        "key_cols": ("exchange", "symbol", "timeframe"),
        "all_cols": (
            "exchange",
            "symbol",
            "timeframe",
            "ts",
            "datetime",
            "oi_base",
            "oi_quote",
            "oi_contracts",
            "collected_ts",
        ),
    },
    "long_short_ratios": {
        "key_cols": ("exchange", "symbol", "timeframe", "series"),
        "all_cols": (
            "exchange",
            "symbol",
            "timeframe",
            "series",
            "ts",
            "datetime",
            "long_short_ratio",
            "long_account",
            "short_account",
            "collected_ts",
        ),
    },
    "taker_buy_sell": {
        "key_cols": ("exchange", "symbol", "timeframe"),
        "all_cols": (
            "exchange",
            "symbol",
            "timeframe",
            "ts",
            "datetime",
            "buy_sell_ratio",
            "buy_volume",
            "sell_volume",
            "collected_ts",
        ),
    },
    "market_snapshots": {
        "key_cols": ("exchange", "market_type", "symbol"),
        "all_cols": (
            "exchange",
            "market_type",
            "symbol",
            "ts",
            "datetime",
            "last",
            "mark",
            "index_price",
            "bid",
            "ask",
            "spread_bp",
            "funding_rate",
            "quote_volume_24h",
            "raw_json",
        ),
    },
}


def _chunk_bucket_key(ts: int) -> str:
    bucket_start_ts = (int(ts) // _COLD_CHUNK_SPAN_MS) * _COLD_CHUNK_SPAN_MS
    return (ms_to_iso(bucket_start_ts) or str(bucket_start_ts))[:10]


def _compress_bytes(raw: bytes, codec: str) -> bytes:
    if codec == "zlib":
        return zlib.compress(raw, level=9)
    if codec == "lzma":
        return lzma.compress(raw)
    raise ValueError(f"Unsupported compression codec {codec!r}; expected one of {_SUPPORTED_CODECS}")


def _decompress_bytes(blob: bytes, codec: str) -> bytes:
    if codec == "zlib":
        return zlib.decompress(blob)
    if codec == "lzma":
        return lzma.decompress(blob)
    raise ValueError(f"Unsupported compression codec {codec!r}; expected one of {_SUPPORTED_CODECS}")


def _encode_and_verify_chunk(
    table_name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    codec: str = "zlib",
) -> Tuple[bytes, int, int, str, int, int]:
    """Serialize, compress, and round-trip verify a non-empty sorted chunk."""
    if not rows:
        raise ValueError("Cannot encode an empty chunk")
    spec = _ARCHIVE_TABLE_SPECS[table_name]
    all_cols: Tuple[str, ...] = spec["all_cols"]
    sorted_rows = sorted(rows, key=lambda r: int(r["ts"]))
    matrix = [[r[c] for c in all_cols] for r in sorted_rows]
    payload_obj = {
        "v": 1,
        "table": table_name,
        "cols": list(all_cols),
        "rows": matrix,
    }
    raw_bytes = json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    compressed = _compress_bytes(raw_bytes, codec)

    # Mandatory round-trip integrity verification before any hot-row deletion.
    roundtrip_raw = _decompress_bytes(compressed, codec)
    if hashlib.sha256(roundtrip_raw).hexdigest() != digest:
        raise RuntimeError(f"Chunk round-trip SHA256 verification failed for {table_name}")
    roundtrip_obj = json.loads(roundtrip_raw.decode("utf-8"))
    rt_rows = roundtrip_obj.get("rows") or []
    rt_cols = roundtrip_obj.get("cols") or []
    if list(rt_cols) != list(all_cols) or len(rt_rows) != len(sorted_rows):
        raise RuntimeError(f"Chunk round-trip row/column verification failed for {table_name}")
    ts_idx = all_cols.index("ts")
    min_ts = int(sorted_rows[0]["ts"])
    max_ts = int(sorted_rows[-1]["ts"])
    if int(rt_rows[0][ts_idx]) != min_ts or int(rt_rows[-1][ts_idx]) != max_ts:
        raise RuntimeError(f"Chunk round-trip timestamp bounds mismatch for {table_name}")

    return compressed, len(raw_bytes), len(compressed), digest, min_ts, max_ts


def _decode_chunk_rows(
    blob: bytes,
    *,
    codec: str,
    expected_sha256: Optional[str] = None,
    expected_row_count: Optional[int] = None,
) -> List[Dict[str, Any]]:
    raw = _decompress_bytes(blob, codec)
    if expected_sha256 is not None:
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha256:
            raise ValueError(
                f"Cold chunk SHA256 mismatch: expected={expected_sha256}, actual={actual_sha}"
            )
    obj = json.loads(raw.decode("utf-8"))
    cols = obj["cols"]
    matrix = obj["rows"]
    if expected_row_count is not None and len(matrix) != int(expected_row_count):
        raise ValueError(
            f"Cold chunk row_count mismatch: expected={expected_row_count}, actual={len(matrix)}"
        )
    return [dict(zip(cols, row)) for row in matrix]


def _decode_chunk_timestamps(
    blob: bytes,
    *,
    codec: str,
    expected_sha256: Optional[str] = None,
    expected_row_count: Optional[int] = None,
) -> List[int]:
    raw = _decompress_bytes(blob, codec)
    if expected_sha256 is not None:
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha256:
            raise ValueError(
                f"Cold chunk SHA256 mismatch: expected={expected_sha256}, actual={actual_sha}"
            )
    obj = json.loads(raw.decode("utf-8"))
    cols = obj["cols"]
    matrix = obj["rows"]
    if expected_row_count is not None and len(matrix) != int(expected_row_count):
        raise ValueError(
            f"Cold chunk row_count mismatch: expected={expected_row_count}, actual={len(matrix)}"
        )
    ts_idx = cols.index("ts")
    return [int(row[ts_idx]) for row in matrix]


# ---------------------------------------------------------------------------
# SQLite Archive Store
# ---------------------------------------------------------------------------

class SOXLArchiveStore:
    """基于 SQLite 的 SOXL 多维度行情与衍生品数据归集存储。"""

    def __init__(self, db_path: str | Path = DEFAULT_ARCHIVE_DB_PATH) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout=5000;")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def __enter__(self) -> "SOXLArchiveStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS klines (
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    ts INTEGER NOT NULL,
                    datetime TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    base_volume REAL NOT NULL,
                    quote_volume REAL,
                    taker_buy_base_volume REAL,
                    taker_buy_quote_volume REAL,
                    closed INTEGER NOT NULL,
                    collected_ts INTEGER NOT NULL,
                    PRIMARY KEY (exchange, symbol, timeframe, ts)
                );
                CREATE INDEX IF NOT EXISTS idx_klines_tf_ts
                    ON klines (exchange, symbol, timeframe, ts);

                CREATE TABLE IF NOT EXISTS funding_rates (
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    ts INTEGER NOT NULL,
                    datetime TEXT NOT NULL,
                    funding_rate REAL NOT NULL,
                    mark_price REAL,
                    funding_interval_hours REAL,
                    collected_ts INTEGER NOT NULL,
                    PRIMARY KEY (exchange, symbol, ts)
                );
                CREATE INDEX IF NOT EXISTS idx_funding_ts
                    ON funding_rates (exchange, symbol, ts);

                CREATE TABLE IF NOT EXISTS open_interest (
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    ts INTEGER NOT NULL,
                    datetime TEXT NOT NULL,
                    oi_base REAL,
                    oi_quote REAL,
                    oi_contracts REAL,
                    collected_ts INTEGER NOT NULL,
                    PRIMARY KEY (exchange, symbol, timeframe, ts)
                );
                CREATE INDEX IF NOT EXISTS idx_oi_tf_ts
                    ON open_interest (exchange, symbol, timeframe, ts);

                CREATE TABLE IF NOT EXISTS long_short_ratios (
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    series TEXT NOT NULL,
                    ts INTEGER NOT NULL,
                    datetime TEXT NOT NULL,
                    long_short_ratio REAL,
                    long_account REAL,
                    short_account REAL,
                    collected_ts INTEGER NOT NULL,
                    PRIMARY KEY (exchange, symbol, timeframe, series, ts)
                );
                CREATE INDEX IF NOT EXISTS idx_ls_tf_ts
                    ON long_short_ratios (exchange, symbol, timeframe, series, ts);

                CREATE TABLE IF NOT EXISTS taker_buy_sell (
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    ts INTEGER NOT NULL,
                    datetime TEXT NOT NULL,
                    buy_sell_ratio REAL,
                    buy_volume REAL,
                    sell_volume REAL,
                    collected_ts INTEGER NOT NULL,
                    PRIMARY KEY (exchange, symbol, timeframe, ts)
                );
                CREATE INDEX IF NOT EXISTS idx_taker_tf_ts
                    ON taker_buy_sell (exchange, symbol, timeframe, ts);

                CREATE TABLE IF NOT EXISTS market_snapshots (
                    exchange TEXT NOT NULL,
                    market_type TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    ts INTEGER NOT NULL,
                    datetime TEXT NOT NULL,
                    last REAL,
                    mark REAL,
                    index_price REAL,
                    bid REAL,
                    ask REAL,
                    spread_bp REAL,
                    funding_rate REAL,
                    quote_volume_24h REAL,
                    raw_json TEXT,
                    PRIMARY KEY (exchange, market_type, symbol, ts)
                );
                CREATE INDEX IF NOT EXISTS idx_snapshots_ts
                    ON market_snapshots (exchange, market_type, symbol, ts);

                CREATE TABLE IF NOT EXISTS collector_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_ts INTEGER NOT NULL,
                    started_iso TEXT NOT NULL,
                    finished_ts INTEGER,
                    finished_iso TEXT,
                    status TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    rows_upserted INTEGER NOT NULL DEFAULT 0,
                    gaps_filled INTEGER NOT NULL DEFAULT 0,
                    errors_json TEXT,
                    summary_json TEXT
                );

                CREATE TABLE IF NOT EXISTS cold_archive_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    table_name TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL DEFAULT '',
                    series TEXT NOT NULL DEFAULT '',
                    market_type TEXT NOT NULL DEFAULT '',
                    chunk_key TEXT NOT NULL,
                    min_ts INTEGER NOT NULL,
                    max_ts INTEGER NOT NULL,
                    row_count INTEGER NOT NULL,
                    codec TEXT NOT NULL,
                    raw_bytes INTEGER NOT NULL,
                    compressed_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    payload BLOB NOT NULL,
                    created_ts INTEGER NOT NULL,
                    UNIQUE (table_name, exchange, symbol, timeframe, series, market_type, chunk_key)
                );
                CREATE INDEX IF NOT EXISTS idx_cold_chunks_lookup
                    ON cold_archive_chunks (table_name, exchange, symbol, timeframe, series, market_type, min_ts, max_ts);

                CREATE TABLE IF NOT EXISTS checked_gaps (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    gap_start_ms INTEGER NOT NULL,
                    gap_end_ms INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'checked',
                    retry_after_ms INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY (symbol, timeframe, gap_start_ms)
                );
                """
            )
            # P1-09: Idempotent column migrations for existing market_archive.sqlite files
            kline_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(klines)").fetchall()
            }
            if "taker_buy_base_volume" not in kline_cols:
                self._conn.execute("ALTER TABLE klines ADD COLUMN taker_buy_base_volume REAL")
            if "taker_buy_quote_volume" not in kline_cols:
                self._conn.execute("ALTER TABLE klines ADD COLUMN taker_buy_quote_volume REAL")
            gap_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(checked_gaps)").fetchall()
            }
            if "attempts" not in gap_cols:
                self._conn.execute(
                    "ALTER TABLE checked_gaps ADD COLUMN attempts INTEGER NOT NULL DEFAULT 1"
                )

    # -- Upsert helpers -----------------------------------------------------

    def should_skip_checked_gap(
        self,
        *,
        symbol: str,
        timeframe: str,
        gap_start_ms: int,
        now_ms: int,
    ) -> bool:
        """Return True when a gap was already checked and is still inside its retry backoff window."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT status, retry_after_ms
                FROM checked_gaps
                WHERE symbol = ? AND timeframe = ? AND gap_start_ms = ?
                """,
                (str(symbol), str(timeframe), int(gap_start_ms)),
            ).fetchone()
        if row is None:
            return False
        retry_after = int(row["retry_after_ms"] or 0)
        return retry_after > int(now_ms)

    def get_checked_gap_attempts(
        self,
        *,
        symbol: str,
        timeframe: str,
        gap_start_ms: int,
    ) -> int:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT attempts
                FROM checked_gaps
                WHERE symbol = ? AND timeframe = ? AND gap_start_ms = ?
                """,
                (str(symbol), str(timeframe), int(gap_start_ms)),
            ).fetchone()
        return int(row["attempts"] or 0) if row is not None else 0

    def record_checked_gap(
        self,
        *,
        symbol: str,
        timeframe: str,
        gap_start_ms: int,
        gap_end_ms: int,
        status: str,
        retry_after_ms: int,
    ) -> None:
        """Persist gap-check state and retry backoff timestamp to SQLite (P1-09)."""
        with self._lock:
            with self._lock, self._conn:
                self._conn.execute(
                    """
                    INSERT INTO checked_gaps (
                        symbol, timeframe, gap_start_ms, gap_end_ms, status, retry_after_ms, attempts
                    ) VALUES (?, ?, ?, ?, ?, ?, 1)
                    ON CONFLICT(symbol, timeframe, gap_start_ms) DO UPDATE SET
                        gap_end_ms = excluded.gap_end_ms,
                        status = excluded.status,
                        retry_after_ms = excluded.retry_after_ms,
                        attempts = checked_gaps.attempts + 1
                    """,
                    (
                        str(symbol),
                        str(timeframe),
                        int(gap_start_ms),
                        int(gap_end_ms),
                        str(status),
                        int(retry_after_ms),
                    ),
                )

    def upsert_klines(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        rows: Iterable[Mapping[str, Any]],
        collected_ts: int,
    ) -> int:
        payload: List[Tuple[Any, ...]] = []
        for r in rows:
            if r.get("closed") is not True or r.get("ts") is None:
                continue
            try:
                ts = int(r["ts"])
                o = float(r["open"])
                h = float(r["high"])
                l = float(r["low"])
                c = float(r["close"])
                bv_raw = r.get("base_volume")
                if bv_raw is None:
                    bv_raw = r.get("volume")
                bv = float(0.0 if bv_raw is None else bv_raw)
            except (TypeError, ValueError, KeyError) as exc:
                logger.warning(
                    "upsert_klines 跳过格式异常 K 线行 (%s %s ts=%s): %s",
                    symbol,
                    timeframe,
                    r.get("ts"),
                    exc,
                )
                continue

            # P1-09: Strict row-level OHLCV quality validation (finite positive OHLC, envelope, non-negative volume)
            if not (
                math.isfinite(o)
                and math.isfinite(h)
                and math.isfinite(l)
                and math.isfinite(c)
                and math.isfinite(bv)
                and o > 0.0
                and h > 0.0
                and l > 0.0
                and c > 0.0
                and h >= max(o, c)
                and l <= min(o, c)
                and h >= l
                and bv >= 0.0
            ):
                logger.warning(
                    "upsert_klines 跳过质量校验失败 K 线行 (%s %s ts=%s): O=%s H=%s L=%s C=%s V=%s",
                    symbol,
                    timeframe,
                    ts,
                    o,
                    h,
                    l,
                    c,
                    bv,
                )
                continue

            def _opt_nonneg_float(val: Any) -> Optional[float]:
                if val is None:
                    return None
                fval = float(val)
                if not math.isfinite(fval) or fval < 0.0:
                    raise ValueError(f"invalid non-negative float: {val!r}")
                return fval

            try:
                qv = _opt_nonneg_float(r.get("quote_volume"))
                tb_raw = r.get("taker_buy_base_volume")
                if tb_raw is None:
                    tb_raw = r.get("taker_buy_volume")
                tb_base = _opt_nonneg_float(tb_raw)
                tb_quote = _opt_nonneg_float(r.get("taker_buy_quote_volume"))
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "upsert_klines 跳过衍生量能字段异常 K 线行 (%s %s ts=%s): %s",
                    symbol,
                    timeframe,
                    ts,
                    exc,
                )
                continue

            payload.append(
                (
                    exchange,
                    symbol,
                    timeframe,
                    ts,
                    r.get("datetime") or ms_to_iso(ts),
                    o,
                    h,
                    l,
                    c,
                    bv,
                    qv,
                    tb_base,
                    tb_quote,
                    1,
                    int(collected_ts),
                )
            )
        if not payload:
            return 0
        with self._lock:
            with self._lock, self._conn:
                self._conn.executemany(
                    """
                    INSERT INTO klines (
                        exchange, symbol, timeframe, ts, datetime,
                        open, high, low, close, base_volume, quote_volume,
                        taker_buy_base_volume, taker_buy_quote_volume, closed, collected_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(exchange, symbol, timeframe, ts) DO UPDATE SET
                        datetime = excluded.datetime,
                        open = excluded.open,
                        high = excluded.high,
                        low = excluded.low,
                        close = excluded.close,
                        base_volume = excluded.base_volume,
                        quote_volume = excluded.quote_volume,
                        taker_buy_base_volume = COALESCE(
                            excluded.taker_buy_base_volume, klines.taker_buy_base_volume
                        ),
                        taker_buy_quote_volume = COALESCE(
                            excluded.taker_buy_quote_volume, klines.taker_buy_quote_volume
                        ),
                        closed = excluded.closed,
                        collected_ts = excluded.collected_ts
                    """,
                    payload,
                )
        return len(payload)

    def upsert_funding_rates(
        self,
        *,
        exchange: str,
        symbol: str,
        rows: Iterable[Mapping[str, Any]],
        funding_interval_hours: Optional[float],
        collected_ts: int,
    ) -> int:
        payload: List[Tuple[Any, ...]] = []
        for r in rows:
            if r.get("ts") is None or r.get("funding_rate") is None:
                continue
            ts = int(r["ts"])
            iv = r.get("funding_interval_hours", funding_interval_hours)
            payload.append(
                (
                    exchange,
                    symbol,
                    ts,
                    r.get("datetime") or ms_to_iso(ts),
                    float(r["funding_rate"]),
                    None if r.get("mark_price") is None else float(r["mark_price"]),
                    None if iv is None else float(iv),
                    int(collected_ts),
                )
            )
        if not payload:
            return 0
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO funding_rates (
                    exchange, symbol, ts, datetime, funding_rate,
                    mark_price, funding_interval_hours, collected_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(exchange, symbol, ts) DO UPDATE SET
                    datetime = excluded.datetime,
                    funding_rate = excluded.funding_rate,
                    mark_price = COALESCE(excluded.mark_price, funding_rates.mark_price),
                    funding_interval_hours = COALESCE(excluded.funding_interval_hours, funding_rates.funding_interval_hours),
                    collected_ts = excluded.collected_ts
                """,
                payload,
            )
        return len(payload)

    def upsert_open_interest(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        rows: Iterable[Mapping[str, Any]],
        collected_ts: int,
    ) -> int:
        payload: List[Tuple[Any, ...]] = []
        for r in rows:
            if r.get("ts") is None:
                continue
            ts = int(r["ts"])
            oi_base = r.get("oi_base")
            oi_quote = r.get("oi_quote")
            oi_contracts = r.get("oi_contracts")
            if oi_contracts is None and exchange == BINANCE_EXCHANGE:
                oi_contracts = oi_base
            payload.append(
                (
                    exchange,
                    symbol,
                    timeframe,
                    ts,
                    r.get("datetime") or ms_to_iso(ts),
                    None if oi_base is None else float(oi_base),
                    None if oi_quote is None else float(oi_quote),
                    None if oi_contracts is None else float(oi_contracts),
                    int(collected_ts),
                )
            )
        if not payload:
            return 0
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO open_interest (
                    exchange, symbol, timeframe, ts, datetime,
                    oi_base, oi_quote, oi_contracts, collected_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(exchange, symbol, timeframe, ts) DO UPDATE SET
                    datetime = excluded.datetime,
                    oi_base = excluded.oi_base,
                    oi_quote = excluded.oi_quote,
                    oi_contracts = excluded.oi_contracts,
                    collected_ts = excluded.collected_ts
                """,
                payload,
            )
        return len(payload)

    def upsert_long_short_ratios(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        series: str,
        rows: Iterable[Mapping[str, Any]],
        collected_ts: int,
    ) -> int:
        payload: List[Tuple[Any, ...]] = []
        for r in rows:
            if r.get("ts") is None:
                continue
            ts = int(r["ts"])
            payload.append(
                (
                    exchange,
                    symbol,
                    timeframe,
                    series,
                    ts,
                    r.get("datetime") or ms_to_iso(ts),
                    None if r.get("long_short_ratio") is None else float(r["long_short_ratio"]),
                    None if r.get("long_account") is None else float(r["long_account"]),
                    None if r.get("short_account") is None else float(r["short_account"]),
                    int(collected_ts),
                )
            )
        if not payload:
            return 0
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO long_short_ratios (
                    exchange, symbol, timeframe, series, ts, datetime,
                    long_short_ratio, long_account, short_account, collected_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(exchange, symbol, timeframe, series, ts) DO UPDATE SET
                    datetime = excluded.datetime,
                    long_short_ratio = excluded.long_short_ratio,
                    long_account = excluded.long_account,
                    short_account = excluded.short_account,
                    collected_ts = excluded.collected_ts
                """,
                payload,
            )
        return len(payload)

    def upsert_taker_buy_sell(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        rows: Iterable[Mapping[str, Any]],
        collected_ts: int,
    ) -> int:
        payload: List[Tuple[Any, ...]] = []
        for r in rows:
            if r.get("ts") is None:
                continue
            ts = int(r["ts"])
            buy_v = None if r.get("buy_volume") is None else float(r["buy_volume"])
            sell_v = None if r.get("sell_volume") is None else float(r["sell_volume"])
            ratio = r.get("buy_sell_ratio")
            if ratio is None and buy_v is not None and sell_v:
                ratio = buy_v / sell_v
            payload.append(
                (
                    exchange,
                    symbol,
                    timeframe,
                    ts,
                    r.get("datetime") or ms_to_iso(ts),
                    None if ratio is None else float(ratio),
                    buy_v,
                    sell_v,
                    int(collected_ts),
                )
            )
        if not payload:
            return 0
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO taker_buy_sell (
                    exchange, symbol, timeframe, ts, datetime,
                    buy_sell_ratio, buy_volume, sell_volume, collected_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(exchange, symbol, timeframe, ts) DO UPDATE SET
                    datetime = excluded.datetime,
                    buy_sell_ratio = excluded.buy_sell_ratio,
                    buy_volume = excluded.buy_volume,
                    sell_volume = excluded.sell_volume,
                    collected_ts = excluded.collected_ts
                """,
                payload,
            )
        return len(payload)

    def upsert_market_snapshots(
        self,
        rows: Iterable[Mapping[str, Any]],
    ) -> int:
        payload: List[Tuple[Any, ...]] = []
        for r in rows:
            if r.get("ts") is None:
                continue
            ts = int(r["ts"])
            bid = r.get("bid")
            ask = r.get("ask")
            spread_bp = r.get("spread_bp")
            if spread_bp is None and bid and ask and (bid + ask) > 0:
                mid = (float(bid) + float(ask)) / 2.0
                spread_bp = round((float(ask) - float(bid)) / mid * 10_000.0, 4)
            payload.append(
                (
                    str(r["exchange"]),
                    str(r["market_type"]),
                    str(r["symbol"]),
                    ts,
                    r.get("datetime") or ms_to_iso(ts),
                    None if r.get("last") is None else float(r["last"]),
                    None if r.get("mark_price") is None else float(r["mark_price"]),
                    None if r.get("index_price") is None else float(r["index_price"]),
                    None if bid is None else float(bid),
                    None if ask is None else float(ask),
                    None if spread_bp is None else float(spread_bp),
                    None if r.get("funding_rate") is None else float(r["funding_rate"]),
                    None if r.get("quote_volume_24h") is None else float(r["quote_volume_24h"]),
                    json.dumps(dict(r), ensure_ascii=False, sort_keys=True),
                )
            )
        if not payload:
            return 0
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO market_snapshots (
                    exchange, market_type, symbol, ts, datetime,
                    last, mark, index_price, bid, ask, spread_bp,
                    funding_rate, quote_volume_24h, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(exchange, market_type, symbol, ts) DO UPDATE SET
                    last = excluded.last,
                    mark = excluded.mark,
                    index_price = excluded.index_price,
                    bid = excluded.bid,
                    ask = excluded.ask,
                    spread_bp = excluded.spread_bp,
                    funding_rate = excluded.funding_rate,
                    quote_volume_24h = excluded.quote_volume_24h,
                    raw_json = excluded.raw_json
                """,
                payload,
            )
        return len(payload)

    # -- Run Audit ----------------------------------------------------------

    def start_run(self, *, mode: str, started_ts: int) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO collector_runs (started_ts, started_iso, status, mode)
                VALUES (?, ?, 'running', ?)
                """,
                (int(started_ts), ms_to_iso(started_ts), mode),
            )
            return int(cur.lastrowid)

    def finish_run(
        self,
        run_id: int,
        *,
        status: str,
        finished_ts: int,
        rows_upserted: int,
        gaps_filled: int,
        errors: Sequence[Mapping[str, Any]],
        summary: Mapping[str, Any],
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE collector_runs
                SET finished_ts = ?,
                    finished_iso = ?,
                    status = ?,
                    rows_upserted = ?,
                    gaps_filled = ?,
                    errors_json = ?,
                    summary_json = ?
                WHERE id = ?
                """,
                (
                    int(finished_ts),
                    ms_to_iso(finished_ts),
                    status,
                    int(rows_upserted),
                    int(gaps_filled),
                    json.dumps(list(errors), ensure_ascii=False) if errors else None,
                    json.dumps(dict(summary), ensure_ascii=False),
                    int(run_id),
                ),
            )

    # -- Query & Gap Helpers ------------------------------------------------

    def _where_clause(
        self, filters: Mapping[str, Any]
    ) -> Tuple[str, List[Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        for col, val in filters.items():
            if val is not None:
                clauses.append(f"{col} = ?")
                params.append(val)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, params

    def _cold_chunk_where(
        self,
        table: str,
        *,
        min_ts: Optional[int] = None,
        max_ts: Optional[int] = None,
        filters: Mapping[str, Any],
    ) -> Tuple[str, List[Any]]:
        clauses: List[str] = ["table_name = ?"]
        params: List[Any] = [table]
        for col in ("exchange", "symbol", "timeframe", "series", "market_type"):
            val = filters.get(col)
            if val is not None:
                clauses.append(f"{col} = ?")
                params.append(val)
        if min_ts is not None:
            clauses.append("max_ts >= ?")
            params.append(int(min_ts))
        if max_ts is not None:
            clauses.append("min_ts <= ?")
            params.append(int(max_ts))
        return f"WHERE {' AND '.join(clauses)}", params

    def get_max_ts(self, table: str, **filters: Any) -> Optional[int]:
        where, params = self._where_clause(filters)
        with self._lock:
            row = self._conn.execute(
                f"SELECT MAX(ts) AS max_ts FROM {table} {where}", params
            ).fetchone()
            hot_max = int(row["max_ts"]) if (row is not None and row["max_ts"] is not None) else None
            cold_max: Optional[int] = None
            if table in _ARCHIVE_TABLE_SPECS:
                c_where, c_params = self._cold_chunk_where(table, filters=filters)
                c_row = self._conn.execute(
                    f"SELECT MAX(max_ts) AS max_ts FROM cold_archive_chunks {c_where}",
                    c_params,
                ).fetchone()
                if c_row is not None and c_row["max_ts"] is not None:
                    cold_max = int(c_row["max_ts"])
        if hot_max is None:
            return cold_max
        if cold_max is None:
            return hot_max
        return max(hot_max, cold_max)

    def iter_timestamps(
        self,
        table: str,
        *,
        min_ts: Optional[int] = None,
        max_ts: Optional[int] = None,
        batch_size: int = 1000,
        **filters: Any,
    ) -> Iterator[int]:
        clauses: List[str] = []
        params: List[Any] = []
        for col, val in filters.items():
            if val is not None:
                clauses.append(f"{col} = ?")
                params.append(val)
        if min_ts is not None:
            clauses.append("ts >= ?")
            params.append(int(min_ts))
        if max_ts is not None:
            clauses.append("ts <= ?")
            params.append(int(max_ts))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        def _hot_ts_iter() -> Iterator[int]:
            with self._lock:
                rows = self._conn.execute(
                    f"SELECT ts FROM {table} {where} ORDER BY ts ASC", params
                ).fetchall()
            for r in rows:
                yield int(r["ts"])

        if table not in _ARCHIVE_TABLE_SPECS:
            yield from _hot_ts_iter()
            return

        c_where, c_params = self._cold_chunk_where(
            table, min_ts=min_ts, max_ts=max_ts, filters=filters
        )
        chunk_meta = self._conn.execute(
            f"""
            SELECT id, exchange, symbol, timeframe, series, market_type
            FROM cold_archive_chunks
            {c_where}
            ORDER BY min_ts ASC, id ASC
            """,
            c_params,
        ).fetchall()

        if not chunk_meta:
            yield from _hot_ts_iter()
            return

        by_series: Dict[Tuple[str, str, str, str, str], List[int]] = {}
        for m in chunk_meta:
            s_key = (
                str(m["exchange"]),
                str(m["symbol"]),
                str(m["timeframe"]),
                str(m["series"]),
                str(m["market_type"]),
            )
            by_series.setdefault(s_key, []).append(int(m["id"]))

        def _series_cold_ts_iter(chunk_ids: List[int]) -> Iterator[int]:
            for cid in chunk_ids:
                crow = self._conn.execute(
                    "SELECT codec, sha256, row_count, payload FROM cold_archive_chunks WHERE id = ?",
                    (cid,),
                ).fetchone()
                if crow is None:
                    continue
                ts_list = _decode_chunk_timestamps(
                    bytes(crow["payload"]),
                    codec=str(crow["codec"]),
                    expected_sha256=str(crow["sha256"]),
                    expected_row_count=int(crow["row_count"]),
                )
                for ts in ts_list:
                    if min_ts is not None and ts < int(min_ts):
                        continue
                    if max_ts is not None and ts > int(max_ts):
                        continue
                    yield ts

        streams: List[Iterator[int]] = [
            _series_cold_ts_iter(cids) for cids in by_series.values()
        ]
        streams.append(_hot_ts_iter())

        prev_ts: Optional[int] = None
        for ts in heapq.merge(*streams):
            if prev_ts is not None and ts == prev_ts:
                continue
            prev_ts = ts
            yield ts

    def get_timestamps(
        self,
        table: str,
        *,
        min_ts: Optional[int] = None,
        max_ts: Optional[int] = None,
        **filters: Any,
    ) -> List[int]:
        return list(
            self.iter_timestamps(
                table, min_ts=min_ts, max_ts=max_ts, **filters
            )
        )

    @staticmethod
    def find_internal_gaps(
        timestamps: Iterable[int],
        step_ms: int,
        *,
        tolerance_ms: int = 0,
    ) -> List[Tuple[int, int]]:
        """Return list of missing ``(gap_start_ts, gap_end_ts)`` intervals."""
        if step_ms <= 0:
            return []
        tol = max(0, int(tolerance_ms))
        threshold = int(step_ms) + tol
        gaps: List[Tuple[int, int]] = []
        it = iter(timestamps)
        try:
            prev = int(next(it))
        except StopIteration:
            return []
        for cur in it:
            cur_i = int(cur)
            if cur_i - prev > threshold:
                g_start = max(prev + 1, prev + int(step_ms) - tol)
                g_end = min(cur_i - 1, cur_i - int(step_ms) + tol)
                if g_start <= g_end:
                    gaps.append((g_start, g_end))
            prev = cur_i
        return gaps

    @staticmethod
    def count_internal_gaps(
        timestamps: Iterable[int],
        step_ms: int,
        *,
        tolerance_ms: int = 0,
    ) -> int:
        """Count missing intervals in a streaming pass with O(1) memory."""
        if step_ms <= 0:
            return 0
        tol = max(0, int(tolerance_ms))
        threshold = int(step_ms) + tol
        count = 0
        it = iter(timestamps)
        try:
            prev = int(next(it))
        except StopIteration:
            return 0
        for cur in it:
            cur_i = int(cur)
            if cur_i - prev > threshold:
                g_start = max(prev + 1, prev + int(step_ms) - tol)
                g_end = min(cur_i - 1, cur_i - int(step_ms) + tol)
                if g_start <= g_end:
                    count += 1
            prev = cur_i
        return count

    def iter_rows(
        self,
        table: str,
        *,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
        batch_size: int = 500,
        **filters: Any,
    ) -> Iterator[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        for col, val in filters.items():
            if val is not None:
                clauses.append(f"{col} = ?")
                params.append(val)
        if start_ts is not None:
            clauses.append("ts >= ?")
            params.append(int(start_ts))
        if end_ts is not None:
            clauses.append("ts <= ?")
            params.append(int(end_ts))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        key_cols_sql = (
            f", {', '.join(_ARCHIVE_TABLE_SPECS[table]['key_cols'])}"
            if table in _ARCHIVE_TABLE_SPECS
            else ""
        )

        def _hot_row_iter() -> Iterator[Dict[str, Any]]:
            cur = self._conn.execute(
                f"SELECT * FROM {table} {where} ORDER BY ts ASC{key_cols_sql}", params
            )
            while True:
                batch = cur.fetchmany(batch_size)
                if not batch:
                    break
                for r in batch:
                    yield dict(r)

        if table not in _ARCHIVE_TABLE_SPECS:
            yield from _hot_row_iter()
            return

        c_where, c_params = self._cold_chunk_where(
            table, min_ts=start_ts, max_ts=end_ts, filters=filters
        )
        chunk_meta = self._conn.execute(
            f"""
            SELECT id, exchange, symbol, timeframe, series, market_type
            FROM cold_archive_chunks
            {c_where}
            ORDER BY min_ts ASC, id ASC
            """,
            c_params,
        ).fetchall()

        if not chunk_meta:
            yield from _hot_row_iter()
            return

        key_cols: Tuple[str, ...] = _ARCHIVE_TABLE_SPECS[table]["key_cols"]

        by_series: Dict[Tuple[str, str, str, str, str], List[int]] = {}
        for m in chunk_meta:
            s_key = (
                str(m["exchange"]),
                str(m["symbol"]),
                str(m["timeframe"]),
                str(m["series"]),
                str(m["market_type"]),
            )
            by_series.setdefault(s_key, []).append(int(m["id"]))

        def _row_identity(row: Mapping[str, Any]) -> Tuple[Any, ...]:
            return (int(row["ts"]), *(row.get(c) for c in key_cols))

        def _series_cold_stream(chunk_ids: List[int]) -> Iterator[Tuple[int, int, Tuple[Any, ...], Dict[str, Any]]]:
            for cid in chunk_ids:
                crow = self._conn.execute(
                    "SELECT codec, sha256, row_count, payload FROM cold_archive_chunks WHERE id = ?",
                    (cid,),
                ).fetchone()
                if crow is None:
                    continue
                rows = _decode_chunk_rows(
                    bytes(crow["payload"]),
                    codec=str(crow["codec"]),
                    expected_sha256=str(crow["sha256"]),
                    expected_row_count=int(crow["row_count"]),
                )
                for row in rows:
                    ts = int(row["ts"])
                    if start_ts is not None and ts < int(start_ts):
                        continue
                    if end_ts is not None and ts > int(end_ts):
                        continue
                    yield (ts, 0, _row_identity(row), row)

        def _hot_stream() -> Iterator[Tuple[int, int, Tuple[Any, ...], Dict[str, Any]]]:
            for row in _hot_row_iter():
                yield (int(row["ts"]), 1, _row_identity(row), row)

        streams: List[Iterator[Tuple[int, int, Tuple[Any, ...], Dict[str, Any]]]] = [
            _series_cold_stream(cids) for cids in by_series.values()
        ]
        streams.append(_hot_stream())

        # Merge ordered by (ts, series_identity, source_priority).
        # Because source_priority is 0 for cold and 1 for hot, if both exist for the same
        # (ts, series_identity), buffering the pending item lets hot overwrite cold.
        pending_ident: Optional[Tuple[Any, ...]] = None
        pending_row: Optional[Dict[str, Any]] = None
        for ts, _prio, ident, row in heapq.merge(*streams, key=lambda item: (item[0], item[2], item[1])):
            if pending_ident is not None and ident != pending_ident:
                assert pending_row is not None
                yield pending_row
            pending_ident = ident
            pending_row = row
        if pending_row is not None:
            yield pending_row

    def _query_rows(
        self,
        table: str,
        *,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
        **filters: Any,
    ) -> List[Dict[str, Any]]:
        return list(
            self.iter_rows(table, start_ts=start_ts, end_ts=end_ts, **filters)
        )

    def iter_klines(
        self,
        *,
        exchange: str = BINANCE_EXCHANGE,
        symbol: str = BINANCE_SYMBOL,
        timeframe: str = "1h",
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        return self.iter_rows(
            "klines",
            exchange=exchange,
            symbol=symbol,
            timeframe=timeframe,
            start_ts=start_ts,
            end_ts=end_ts,
        )

    def query_klines(
        self,
        *,
        exchange: str = BINANCE_EXCHANGE,
        symbol: str = BINANCE_SYMBOL,
        timeframe: str = "1h",
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return list(
            self.iter_klines(
                exchange=exchange,
                symbol=symbol,
                timeframe=timeframe,
                start_ts=start_ts,
                end_ts=end_ts,
            )
        )

    def iter_funding_rates(
        self,
        *,
        exchange: Optional[str] = None,
        symbol: Optional[str] = None,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        return self.iter_rows(
            "funding_rates",
            exchange=exchange,
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
        )

    def query_funding_rates(
        self,
        *,
        exchange: Optional[str] = None,
        symbol: Optional[str] = None,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return list(
            self.iter_funding_rates(
                exchange=exchange,
                symbol=symbol,
                start_ts=start_ts,
                end_ts=end_ts,
            )
        )

    def iter_open_interest(
        self,
        *,
        exchange: Optional[str] = None,
        symbol: Optional[str] = None,
        timeframe: str = "1h",
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        return self.iter_rows(
            "open_interest",
            exchange=exchange,
            symbol=symbol,
            timeframe=timeframe,
            start_ts=start_ts,
            end_ts=end_ts,
        )

    def query_open_interest(
        self,
        *,
        exchange: Optional[str] = None,
        symbol: Optional[str] = None,
        timeframe: str = "1h",
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return list(
            self.iter_open_interest(
                exchange=exchange,
                symbol=symbol,
                timeframe=timeframe,
                start_ts=start_ts,
                end_ts=end_ts,
            )
        )

    def iter_long_short_ratios(
        self,
        *,
        exchange: Optional[str] = None,
        symbol: Optional[str] = None,
        timeframe: str = "1h",
        series: Optional[str] = None,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        return self.iter_rows(
            "long_short_ratios",
            exchange=exchange,
            symbol=symbol,
            timeframe=timeframe,
            series=series,
            start_ts=start_ts,
            end_ts=end_ts,
        )

    def query_long_short_ratios(
        self,
        *,
        exchange: Optional[str] = None,
        symbol: Optional[str] = None,
        timeframe: str = "1h",
        series: Optional[str] = None,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return list(
            self.iter_long_short_ratios(
                exchange=exchange,
                symbol=symbol,
                timeframe=timeframe,
                series=series,
                start_ts=start_ts,
                end_ts=end_ts,
            )
        )

    def iter_taker_buy_sell(
        self,
        *,
        exchange: Optional[str] = None,
        symbol: Optional[str] = None,
        timeframe: str = "1h",
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        return self.iter_rows(
            "taker_buy_sell",
            exchange=exchange,
            symbol=symbol,
            timeframe=timeframe,
            start_ts=start_ts,
            end_ts=end_ts,
        )

    def query_taker_buy_sell(
        self,
        *,
        exchange: Optional[str] = None,
        symbol: Optional[str] = None,
        timeframe: str = "1h",
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return list(
            self.iter_taker_buy_sell(
                exchange=exchange,
                symbol=symbol,
                timeframe=timeframe,
                start_ts=start_ts,
                end_ts=end_ts,
            )
        )

    def iter_market_snapshots(
        self,
        *,
        exchange: Optional[str] = None,
        market_type: Optional[str] = None,
        symbol: Optional[str] = None,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        return self.iter_rows(
            "market_snapshots",
            exchange=exchange,
            market_type=market_type,
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
        )

    def query_market_snapshots(
        self,
        *,
        exchange: Optional[str] = None,
        market_type: Optional[str] = None,
        symbol: Optional[str] = None,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return list(
            self.iter_market_snapshots(
                exchange=exchange,
                market_type=market_type,
                symbol=symbol,
                start_ts=start_ts,
                end_ts=end_ts,
            )
        )

    def get_storage_stats(self) -> Dict[str, Any]:
        hot_rows = 0
        for tbl in _ARCHIVE_TABLE_SPECS:
            row = self._conn.execute(f"SELECT COUNT(*) AS cnt FROM {tbl}").fetchone()
            hot_rows += int(row["cnt"]) if row else 0

        cold_row = self._conn.execute(
            """
            SELECT
                COUNT(*) AS chunks,
                COALESCE(SUM(row_count), 0) AS cold_rows,
                COALESCE(SUM(raw_bytes), 0) AS raw_bytes,
                COALESCE(SUM(compressed_bytes), 0) AS compressed_bytes
            FROM cold_archive_chunks
            """
        ).fetchone()
        cold_chunks = int(cold_row["chunks"]) if cold_row else 0
        cold_rows = int(cold_row["cold_rows"]) if cold_row else 0
        raw_bytes = int(cold_row["raw_bytes"]) if cold_row else 0
        compressed_bytes = int(cold_row["compressed_bytes"]) if cold_row else 0
        savings_pct = (
            round((1.0 - (compressed_bytes / raw_bytes)) * 100.0, 2)
            if raw_bytes > 0
            else 0.0
        )
        compression_ratio = (
            round(raw_bytes / compressed_bytes, 2)
            if compressed_bytes > 0
            else 0.0
        )
        db_size_bytes = 0
        if self.db_path != ":memory:" and Path(self.db_path).exists():
            db_size_bytes = int(os.path.getsize(self.db_path))
        return {
            "hot_rows": hot_rows,
            "cold_rows": cold_rows,
            "total_rows": hot_rows + cold_rows,
            "cold_chunks": cold_chunks,
            "raw_bytes": raw_bytes,
            "compressed_bytes": compressed_bytes,
            "compression_ratio": compression_ratio,
            "savings_pct": savings_pct,
            "db_size_bytes": db_size_bytes,
        }

    def compress_cold_data(
        self,
        *,
        hot_days: int = DEFAULT_HOT_RETENTION_DAYS,
        now_ms: Optional[int] = None,
        codec: str = "zlib",
        tables: Optional[Sequence[str]] = None,
        vacuum: bool = False,
    ) -> Dict[str, Any]:
        """Archive rows older than ``hot_days`` into verified compressed chunks and delete hot rows."""
        if int(hot_days) < 0:
            raise ValueError("hot_days must be >= 0")
        if codec not in _SUPPORTED_CODECS:
            raise ValueError(f"Unsupported codec {codec!r}; expected one of {_SUPPORTED_CODECS}")
        target_tables = tuple(tables) if tables is not None else tuple(_ARCHIVE_TABLE_SPECS.keys())
        for tbl in target_tables:
            if tbl not in _ARCHIVE_TABLE_SPECS:
                raise ValueError(f"Unsupported archive table {tbl!r}")

        ref_now = int(now_ms) if now_ms is not None else int(exdata_exchanges._now_ms())
        cutoff_ts = ref_now - int(hot_days) * DAY_MS
        created_ts = ref_now

        chunks_written = 0
        rows_archived = 0
        hot_rows_deleted = 0
        total_raw_bytes = 0
        total_compressed_bytes = 0
        by_table: Dict[str, Dict[str, int]] = {}

        for tbl in target_tables:
            spec = _ARCHIVE_TABLE_SPECS[tbl]
            key_cols: Tuple[str, ...] = spec["key_cols"]
            key_cols_sql = ", ".join(key_cols)
            series_rows = self._conn.execute(
                f"""
                SELECT DISTINCT {key_cols_sql}
                FROM {tbl}
                WHERE ts < ?
                ORDER BY {key_cols_sql}
                """,
                (cutoff_ts,),
            ).fetchall()

            tbl_chunks = 0
            tbl_archived = 0
            tbl_deleted = 0

            for s_row in series_rows:
                key_vals = {c: s_row[c] for c in key_cols}
                key_clauses = [f"{c} = ?" for c in key_cols]
                key_params = [key_vals[c] for c in key_cols]
                key_where = " AND ".join(key_clauses)

                # Group hot rows for this series by weekly bucket using SQLite integer division.
                buckets = self._conn.execute(
                    f"""
                    SELECT DISTINCT ((ts / ?) * ?) AS bucket_start
                    FROM {tbl}
                    WHERE {key_where} AND ts < ?
                    ORDER BY bucket_start ASC
                    """,
                    (_COLD_CHUNK_SPAN_MS, _COLD_CHUNK_SPAN_MS, *key_params, cutoff_ts),
                ).fetchall()

                for b_row in buckets:
                    b_start = int(b_row["bucket_start"])
                    b_end = min(cutoff_ts - 1, b_start + _COLD_CHUNK_SPAN_MS - 1)
                    if b_start > b_end:
                        continue
                    hot_rows = [
                        dict(r)
                        for r in self._conn.execute(
                            f"""
                            SELECT * FROM {tbl}
                            WHERE {key_where} AND ts >= ? AND ts <= ?
                            ORDER BY ts ASC
                            """,
                            (*key_params, b_start, b_end),
                        ).fetchall()
                    ]
                    if not hot_rows:
                        continue

                    chunk_key = _chunk_bucket_key(b_start)
                    ex_val = str(key_vals.get("exchange", ""))
                    sym_val = str(key_vals.get("symbol", ""))
                    tf_val = str(key_vals.get("timeframe", ""))
                    ser_val = str(key_vals.get("series", ""))
                    mt_val = str(key_vals.get("market_type", ""))

                    with self._lock, self._conn:
                        existing = self._conn.execute(
                            """
                            SELECT id, codec, sha256, row_count, payload
                            FROM cold_archive_chunks
                            WHERE table_name = ? AND exchange = ? AND symbol = ?
                              AND timeframe = ? AND series = ? AND market_type = ?
                              AND chunk_key = ?
                            """,
                            (tbl, ex_val, sym_val, tf_val, ser_val, mt_val, chunk_key),
                        ).fetchone()

                        merged_by_ts: Dict[int, Dict[str, Any]] = {}
                        if existing is not None:
                            old_rows = _decode_chunk_rows(
                                bytes(existing["payload"]),
                                codec=str(existing["codec"]),
                                expected_sha256=str(existing["sha256"]),
                                expected_row_count=int(existing["row_count"]),
                            )
                            for r in old_rows:
                                merged_by_ts[int(r["ts"])] = r
                        for r in hot_rows:
                            merged_by_ts[int(r["ts"])] = r

                        merged_rows = [merged_by_ts[t] for t in sorted(merged_by_ts)]
                        compressed_blob, raw_sz, comp_sz, digest, min_ts, max_ts = (
                            _encode_and_verify_chunk(tbl, merged_rows, codec=codec)
                        )

                        self._conn.execute(
                            """
                            INSERT INTO cold_archive_chunks (
                                table_name, exchange, symbol, timeframe, series, market_type,
                                chunk_key, min_ts, max_ts, row_count, codec,
                                raw_bytes, compressed_bytes, sha256, payload, created_ts
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(table_name, exchange, symbol, timeframe, series, market_type, chunk_key)
                            DO UPDATE SET
                                min_ts = excluded.min_ts,
                                max_ts = excluded.max_ts,
                                row_count = excluded.row_count,
                                codec = excluded.codec,
                                raw_bytes = excluded.raw_bytes,
                                compressed_bytes = excluded.compressed_bytes,
                                sha256 = excluded.sha256,
                                payload = excluded.payload,
                                created_ts = excluded.created_ts
                            """,
                            (
                                tbl,
                                ex_val,
                                sym_val,
                                tf_val,
                                ser_val,
                                mt_val,
                                chunk_key,
                                min_ts,
                                max_ts,
                                len(merged_rows),
                                codec,
                                raw_sz,
                                comp_sz,
                                digest,
                                sqlite3.Binary(compressed_blob),
                                created_ts,
                            ),
                        )

                        del_cur = self._conn.execute(
                            f"""
                            DELETE FROM {tbl}
                            WHERE {key_where} AND ts >= ? AND ts <= ?
                            """,
                            (*key_params, b_start, b_end),
                        )
                        if del_cur.rowcount != len(hot_rows):
                            raise RuntimeError(
                                f"Hot row delete count mismatch for {tbl} {chunk_key}: "
                                f"expected={len(hot_rows)}, deleted={del_cur.rowcount}"
                            )

                    chunks_written += 1
                    rows_archived += len(hot_rows)
                    hot_rows_deleted += int(del_cur.rowcount)
                    total_raw_bytes += raw_sz
                    total_compressed_bytes += comp_sz
                    tbl_chunks += 1
                    tbl_archived += len(hot_rows)
                    tbl_deleted += int(del_cur.rowcount)

            if tbl_chunks > 0:
                by_table[tbl] = {
                    "chunks_written": tbl_chunks,
                    "rows_archived": tbl_archived,
                    "hot_rows_deleted": tbl_deleted,
                }

        vacuumed = False
        if vacuum and self.db_path != ":memory:":
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            self._conn.execute("VACUUM;")
            vacuumed = True

        return {
            "hot_days": int(hot_days),
            "cutoff_ts": cutoff_ts,
            "cutoff_iso": ms_to_iso(cutoff_ts),
            "codec": codec,
            "chunks_written": chunks_written,
            "rows_archived": rows_archived,
            "hot_rows_deleted": hot_rows_deleted,
            "raw_bytes": total_raw_bytes,
            "compressed_bytes": total_compressed_bytes,
            "vacuumed": vacuumed,
            "by_table": by_table,
            "storage": self.get_storage_stats(),
        }

    def decompress_cold_data(
        self,
        *,
        table_name: Optional[str] = None,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
        delete_chunks: bool = False,
        vacuum: bool = False,
    ) -> Dict[str, Any]:
        """Restore compressed cold chunks back into hot tables with SHA256 verification."""
        if table_name is not None and table_name not in _ARCHIVE_TABLE_SPECS:
            raise ValueError(f"Unsupported archive table {table_name!r}")

        clauses: List[str] = []
        params: List[Any] = []
        if table_name is not None:
            clauses.append("table_name = ?")
            params.append(table_name)
        if start_ts is not None:
            clauses.append("max_ts >= ?")
            params.append(int(start_ts))
        if end_ts is not None:
            clauses.append("min_ts <= ?")
            params.append(int(end_ts))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        chunk_ids = [
            int(r["id"])
            for r in self._conn.execute(
                f"SELECT id FROM cold_archive_chunks {where} ORDER BY min_ts ASC, id ASC",
                params,
            ).fetchall()
        ]

        chunks_restored = 0
        rows_restored = 0
        chunks_deleted = 0

        for cid in chunk_ids:
            crow = self._conn.execute(
                """
                SELECT id, table_name, codec, sha256, row_count, payload
                FROM cold_archive_chunks
                WHERE id = ?
                """,
                (cid,),
            ).fetchone()
            if crow is None:
                continue
            tbl = str(crow["table_name"])
            all_cols: Tuple[str, ...] = _ARCHIVE_TABLE_SPECS[tbl]["all_cols"]
            rows = _decode_chunk_rows(
                bytes(crow["payload"]),
                codec=str(crow["codec"]),
                expected_sha256=str(crow["sha256"]),
                expected_row_count=int(crow["row_count"]),
            )
            if start_ts is not None:
                rows = [r for r in rows if int(r["ts"]) >= int(start_ts)]
            if end_ts is not None:
                rows = [r for r in rows if int(r["ts"]) <= int(end_ts)]

            if rows:
                cols_sql = ", ".join(all_cols)
                placeholders = ", ".join("?" for _ in all_cols)
                payload_tuples = [tuple(r[c] for c in all_cols) for r in rows]
                with self._lock, self._conn:
                    self._conn.executemany(
                        f"INSERT OR IGNORE INTO {tbl} ({cols_sql}) VALUES ({placeholders})",
                        payload_tuples,
                    )
                    if delete_chunks and start_ts is None and end_ts is None:
                        self._conn.execute("DELETE FROM cold_archive_chunks WHERE id = ?", (cid,))
                        chunks_deleted += 1
                rows_restored += len(rows)
            elif delete_chunks and start_ts is None and end_ts is None:
                with self._lock, self._conn:
                    self._conn.execute("DELETE FROM cold_archive_chunks WHERE id = ?", (cid,))
                    chunks_deleted += 1
            chunks_restored += 1

        vacuumed = False
        if vacuum and self.db_path != ":memory:":
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            self._conn.execute("VACUUM;")
            vacuumed = True

        return {
            "chunks_restored": chunks_restored,
            "rows_restored": rows_restored,
            "chunks_deleted": chunks_deleted,
            "vacuumed": vacuumed,
            "storage": self.get_storage_stats(),
        }

    def get_coverage_summary(self) -> Dict[str, Any]:
        def _agg(
            table: str,
            group_cols: Sequence[str],
            step_fn: Callable[[Mapping[str, Any]], Optional[Tuple[int, int]]],
        ) -> List[Dict[str, Any]]:
            cols = ", ".join(group_cols)
            merged: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

            hot_rows = self._conn.execute(
                f"""
                SELECT {cols}, COUNT(*) AS cnt, MIN(ts) AS min_ts, MAX(ts) AS max_ts
                FROM {table}
                GROUP BY {cols}
                ORDER BY {cols}
                """
            ).fetchall()
            for r in hot_rows:
                key = tuple(r[c] for c in group_cols)
                merged[key] = {
                    "count": int(r["cnt"]),
                    "min_ts": int(r["min_ts"]) if r["min_ts"] is not None else None,
                    "max_ts": int(r["max_ts"]) if r["max_ts"] is not None else None,
                    "overlap": False,
                }

            if table in _ARCHIVE_TABLE_SPECS:
                cold_rows = self._conn.execute(
                    f"""
                    SELECT {cols}, SUM(row_count) AS cnt, MIN(min_ts) AS min_ts, MAX(max_ts) AS max_ts
                    FROM cold_archive_chunks
                    WHERE table_name = ?
                    GROUP BY {cols}
                    ORDER BY {cols}
                    """,
                    (table,),
                ).fetchall()
                for r in cold_rows:
                    key = tuple(r[c] for c in group_cols)
                    c_cnt = int(r["cnt"] or 0)
                    c_min = int(r["min_ts"]) if r["min_ts"] is not None else None
                    c_max = int(r["max_ts"]) if r["max_ts"] is not None else None
                    cur = merged.get(key)
                    if cur is None:
                        merged[key] = {"count": c_cnt, "min_ts": c_min, "max_ts": c_max, "overlap": False}
                    else:
                        h_min = cur["min_ts"]
                        h_max = cur["max_ts"]
                        if (
                            h_min is not None
                            and h_max is not None
                            and c_min is not None
                            and c_max is not None
                            and h_min <= c_max
                            and h_max >= c_min
                        ):
                            cur["overlap"] = True
                        cur["count"] += c_cnt
                        if c_min is not None:
                            cur["min_ts"] = c_min if cur["min_ts"] is None else min(cur["min_ts"], c_min)
                        if c_max is not None:
                            cur["max_ts"] = c_max if cur["max_ts"] is None else max(cur["max_ts"], c_max)

            out: List[Dict[str, Any]] = []
            for key in sorted(merged):
                stats = merged[key]
                item = {c: v for c, v in zip(group_cols, key)}
                item["count"] = int(stats["count"])
                item["first_ts"] = stats["min_ts"]
                item["first_iso"] = ms_to_iso(item["first_ts"])
                item["last_ts"] = stats["max_ts"]
                item["last_iso"] = ms_to_iso(item["last_ts"])
                step_info = step_fn(item)
                if step_info and step_info[0]:
                    step_ms, tol_ms = step_info
                    ts_iter = self.iter_timestamps(table, **{c: item[c] for c in group_cols})
                    if stats["overlap"]:
                        dedup_count = 0

                        def _counting_iter() -> Iterator[int]:
                            nonlocal dedup_count
                            for t in ts_iter:
                                dedup_count += 1
                                yield t

                        item["internal_gap_count"] = self.count_internal_gaps(
                            _counting_iter(), step_ms, tolerance_ms=tol_ms
                        )
                        item["count"] = dedup_count
                    else:
                        item["internal_gap_count"] = self.count_internal_gaps(
                            ts_iter, step_ms, tolerance_ms=tol_ms
                        )
                elif stats["overlap"]:
                    item["count"] = sum(
                        1 for _ in self.iter_timestamps(table, **{c: item[c] for c in group_cols})
                    )
                out.append(item)
            return out

        def _tf_step(r: Mapping[str, Any]) -> Optional[Tuple[int, int]]:
            ms = TF_MS.get(str(r["timeframe"]))
            return (ms, 0) if ms else None

        def _funding_step(r: Mapping[str, Any]) -> Optional[Tuple[int, int]]:
            row = self._conn.execute(
                """
                SELECT MAX(funding_interval_hours) AS iv_h
                FROM funding_rates
                WHERE exchange = ? AND symbol = ?
                """,
                (r["exchange"], r["symbol"]),
            ).fetchone()
            iv_h = float(row["iv_h"]) if (row and row["iv_h"]) else None
            if iv_h is None:
                crow = self._conn.execute(
                    """
                    SELECT codec, sha256, row_count, payload
                    FROM cold_archive_chunks
                    WHERE table_name = 'funding_rates' AND exchange = ? AND symbol = ?
                    ORDER BY max_ts DESC
                    LIMIT 1
                    """,
                    (r["exchange"], r["symbol"]),
                ).fetchone()
                if crow is not None:
                    c_rows = _decode_chunk_rows(
                        bytes(crow["payload"]),
                        codec=str(crow["codec"]),
                        expected_sha256=str(crow["sha256"]),
                        expected_row_count=int(crow["row_count"]),
                    )
                    ivs = [
                        float(cr["funding_interval_hours"])
                        for cr in c_rows
                        if cr.get("funding_interval_hours") is not None
                    ]
                    if ivs:
                        iv_h = max(ivs)
            if iv_h is None:
                iv_h = 8.0
            step_ms = int(round(iv_h * HOUR_MS))
            return (step_ms, int(step_ms * 0.25))

        recent_runs = [
            dict(r)
            for r in self._conn.execute(
                """
                SELECT id, started_iso, finished_iso, status, mode, rows_upserted, gaps_filled
                FROM collector_runs
                ORDER BY id DESC
                LIMIT 10
                """
            ).fetchall()
        ]
        return {
            "db_path": self.db_path,
            "klines": _agg("klines", ("exchange", "symbol", "timeframe"), _tf_step),
            "funding_rates": _agg("funding_rates", ("exchange", "symbol"), _funding_step),
            "open_interest": _agg("open_interest", ("exchange", "symbol", "timeframe"), _tf_step),
            "long_short_ratios": _agg("long_short_ratios", ("exchange", "symbol", "timeframe", "series"), _tf_step),
            "taker_buy_sell": _agg("taker_buy_sell", ("exchange", "symbol", "timeframe"), _tf_step),
            "market_snapshots": _agg("market_snapshots", ("exchange", "market_type", "symbol"), lambda _r: None),
            "recent_runs": recent_runs,
            "storage": self.get_storage_stats(),
        }

    def import_snapshot_file(self, snapshot_path: str | Path) -> int:
        """Import an existing ``soxl_usdt_fut_snapshot.json`` into SQLite idempotently."""
        path = Path(snapshot_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        now_ts = int(payload.get("metadata", {}).get("snapshot_ts") or exdata_exchanges._now_ms())
        total = 0

        for tf, rows in (payload.get("klines") or {}).items():
            total += self.upsert_klines(
                exchange=BINANCE_EXCHANGE,
                symbol=BINANCE_SYMBOL,
                timeframe=tf,
                rows=rows,
                collected_ts=now_ts,
            )

        funding_info = payload.get("funding_info") or {}
        iv = funding_info.get("funding_interval_hours")
        total += self.upsert_funding_rates(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            rows=payload.get("funding_history") or payload.get("funding") or [],
            funding_interval_hours=float(iv) if iv is not None else None,
            collected_ts=now_ts,
        )

        for tf, rows in (payload.get("open_interest") or {}).items():
            total += self.upsert_open_interest(
                exchange=BINANCE_EXCHANGE,
                symbol=BINANCE_SYMBOL,
                timeframe=tf,
                rows=rows,
                collected_ts=now_ts,
            )

        for tf, series_map in (payload.get("long_short") or {}).items():
            for s_name, rows in (series_map or {}).items():
                if s_name == "taker_buy_sell":
                    total += self.upsert_taker_buy_sell(
                        exchange=BINANCE_EXCHANGE,
                        symbol=BINANCE_SYMBOL,
                        timeframe=tf,
                        rows=rows or [],
                        collected_ts=now_ts,
                    )
                else:
                    total += self.upsert_long_short_ratios(
                        exchange=BINANCE_EXCHANGE,
                        symbol=BINANCE_SYMBOL,
                        timeframe=tf,
                        series=s_name,
                        rows=rows or [],
                        collected_ts=now_ts,
                    )
        return total

    def export_snapshot_file(
        self,
        snapshot_path: str | Path,
        *,
        symbol: str = BINANCE_SYMBOL,
        exchange: str = BINANCE_EXCHANGE,
    ) -> Optional[Path]:
        """Export/refresh ``soxl_usdt_fut_snapshot.json`` from local SQLite archive (zero API calls).

        Preserves existing ``instrument_spec``, ``leverage_tiers``, and ``funding_info`` when the
        target file already exists; returns ``None`` if no klines exist for ``symbol``.
        """
        out_path = Path(snapshot_path)
        tfs = ("30m", "1h", "4h")
        klines_out: Dict[str, List[Dict[str, Any]]] = {}
        for tf in tfs:
            rows = [
                {
                    "ts": int(r["ts"]),
                    "datetime": r.get("datetime") or ms_to_iso(int(r["ts"])),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "base_volume": float(r["base_volume"]) if r.get("base_volume") is not None else 0.0,
                    "quote_volume": float(r["quote_volume"]) if r.get("quote_volume") is not None else 0.0,
                    "closed": bool(r.get("closed", True)),
                }
                for r in self.query_klines(exchange=exchange, symbol=symbol, timeframe=tf)
                if r.get("closed", True)
            ]
            if not rows:
                return None
            klines_out[tf] = rows

        base: Dict[str, Any] = {}
        if out_path.exists() and out_path.stat().st_size > 0:
            try:
                loaded = json.loads(out_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    base = loaded
            except Exception:
                base = {}

        funding_rows = [
            {
                "ts": int(r["ts"]),
                "datetime": r.get("datetime") or ms_to_iso(int(r["ts"])),
                "funding_rate": float(r["funding_rate"]),
                **(
                    {"mark_price": float(r["mark_price"])}
                    if r.get("mark_price") is not None
                    else {}
                ),
            }
            for r in self.query_funding_rates(exchange=exchange, symbol=symbol)
        ]

        oi_out: Dict[str, List[Dict[str, Any]]] = {}
        ls_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        ls_series = ("global_account_ratio", "top_account_ratio", "top_position_ratio")
        for tf in tfs:
            oi_out[tf] = [
                {
                    "ts": int(r["ts"]),
                    "datetime": r.get("datetime") or ms_to_iso(int(r["ts"])),
                    "oi_base": float(r["oi_base"]) if r.get("oi_base") is not None else None,
                    "oi_quote": float(r["oi_quote"]) if r.get("oi_quote") is not None else None,
                }
                for r in self.query_open_interest(exchange=exchange, symbol=symbol, timeframe=tf)
            ]
            tf_ls: Dict[str, List[Dict[str, Any]]] = {}
            for s_name in ls_series:
                tf_ls[s_name] = [
                    {
                        "ts": int(r["ts"]),
                        "datetime": r.get("datetime") or ms_to_iso(int(r["ts"])),
                        "long_short_ratio": float(r["long_short_ratio"]) if r.get("long_short_ratio") is not None else None,
                        "long_account": float(r["long_account"]) if r.get("long_account") is not None else None,
                        "short_account": float(r["short_account"]) if r.get("short_account") is not None else None,
                    }
                    for r in self.query_long_short_ratios(
                        exchange=exchange, symbol=symbol, timeframe=tf, series=s_name
                    )
                ]
            tf_ls["taker_buy_sell"] = [
                {
                    "ts": int(r["ts"]),
                    "datetime": r.get("datetime") or ms_to_iso(int(r["ts"])),
                    "buy_sell_ratio": float(r["buy_sell_ratio"]) if r.get("buy_sell_ratio") is not None else None,
                    "buy_volume": float(r["buy_volume"]) if r.get("buy_volume") is not None else None,
                    "sell_volume": float(r["sell_volume"]) if r.get("sell_volume") is not None else None,
                }
                for r in self.query_taker_buy_sell(exchange=exchange, symbol=symbol, timeframe=tf)
            ]
            ls_out[tf] = tf_ls

        now_ms = exdata_exchanges._now_ms()
        meta = dict(base.get("metadata") or {})
        meta["snapshot_ts"] = now_ms
        meta["snapshot_iso"] = ms_to_iso(now_ms)
        meta.setdefault("symbol", symbol)
        meta.setdefault("exchange", exchange)
        meta.setdefault("market_type", "futures")
        meta["exported_from_archive"] = True
        meta["klines_coverage"] = {
            tf: {
                "count": len(rows),
                "first_ts": rows[0]["ts"],
                "first_iso": rows[0]["datetime"],
                "last_ts": rows[-1]["ts"],
                "last_iso": rows[-1]["datetime"],
            }
            for tf, rows in klines_out.items()
        }
        common_last = min(
            int(klines_out[tf][-1]["ts"]) + TF_MS[tf] for tf in tfs
        )
        meta["latest_common_closed_decision_ts"] = common_last
        meta["latest_common_closed_decision_iso"] = ms_to_iso(common_last)

        payload = {
            "metadata": meta,
            "instrument_spec": dict(base.get("instrument_spec") or {}),
            "leverage_tiers": dict(base.get("leverage_tiers") or {}),
            "funding_info": dict(base.get("funding_info") or {"funding_interval_hours": 8}),
            "klines": klines_out,
            "funding": funding_rows,
            "open_interest": oi_out,
            "long_short": ls_out,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, out_path)
        return out_path


# ---------------------------------------------------------------------------
# Exchange Fetchers (Binance + OKX)
# ---------------------------------------------------------------------------

def fetch_binance_klines(
    tf: str,
    start_ms: int,
    end_ms: int,
    *,
    symbol: str = BINANCE_SYMBOL,
) -> List[Dict[str, Any]]:
    tf_ms = TF_MS[tf]
    chunk_span = 4500 * tf_ms
    by_ts: Dict[int, Dict[str, Any]] = {}
    cursor = int(start_ms)
    while cursor <= end_ms:
        chunk_end = min(int(end_ms), cursor + chunk_span - 1)
        resp = exdata_api.klines(
            symbol,
            timeframe=tf,
            limit=5000,
            exchange=BINANCE_EXCHANGE,
            market_type="futures",
            start_time=cursor,
            end_time=chunk_end,
        )
        for row in resp.get("klines", []):
            if row.get("closed") is True and row.get("ts") is not None:
                by_ts[int(row["ts"])] = row
        cursor = chunk_end + 1
    return [by_ts[t] for t in sorted(by_ts)]


def fetch_funding_history(
    exchange: str,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    first = exdata_api.funding(
        symbol,
        history_limit=5000,
        exchange=exchange,
        market_type="futures",
        start_time=int(start_ms),
        end_time=int(end_ms),
    )
    info = first.get("current") or {}
    iv_raw = info.get("funding_interval_hours")
    interval_hours = float(iv_raw) if iv_raw is not None else None

    by_ts: Dict[int, Dict[str, Any]] = {}
    hist = first.get("history") or []
    for row in hist:
        if row.get("ts") is not None:
            by_ts[int(row["ts"])] = row

    rows = [by_ts[t] for t in sorted(by_ts)]
    # Forward paginate if Binance hit 5000-row cap
    while exchange == BINANCE_EXCHANGE and len(hist) >= 5000 and rows:
        next_start = int(rows[-1]["ts"]) + 1
        if next_start > end_ms:
            break
        nxt = exdata_api.funding(
            symbol,
            history_limit=5000,
            exchange=exchange,
            market_type="futures",
            start_time=next_start,
            end_time=int(end_ms),
        )
        hist = nxt.get("history") or []
        if not hist:
            break
        added = 0
        for row in hist:
            ts = row.get("ts")
            if ts is not None and int(ts) not in by_ts:
                by_ts[int(ts)] = row
                added += 1
        if added == 0:
            break
        rows = [by_ts[t] for t in sorted(by_ts)]

    return interval_hours, rows


def _parse_binance_deriv_row(series_name: str, row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    ts_raw = row.get("timestamp")
    if ts_raw is None:
        return None
    ts = int(ts_raw)
    dt_iso = ms_to_iso(ts)
    if series_name == "open_interest":
        oi_base = exdata_exchanges._f(row.get("sumOpenInterest"))
        return {
            "ts": ts,
            "datetime": dt_iso,
            "oi_base": oi_base,
            "oi_quote": exdata_exchanges._f(row.get("sumOpenInterestValue")),
            "oi_contracts": oi_base,
        }
    if series_name == "taker_buy_sell":
        return {
            "ts": ts,
            "datetime": dt_iso,
            "buy_sell_ratio": exdata_exchanges._f(row.get("buySellRatio")),
            "buy_volume": exdata_exchanges._f(row.get("buyVol")),
            "sell_volume": exdata_exchanges._f(row.get("sellVol")),
        }
    return {
        "ts": ts,
        "datetime": dt_iso,
        "long_short_ratio": exdata_exchanges._f(row.get("longShortRatio")),
        "long_account": exdata_exchanges._f(row.get("longAccount")),
        "short_account": exdata_exchanges._f(row.get("shortAccount")),
    }


def fetch_binance_derivatives_series(
    series_name: str,
    tf: str,
    start_ms: int,
    end_ms: int,
    *,
    now_ms: Optional[int] = None,
    symbol: str = BINANCE_NATIVE_SYMBOL,
) -> List[Dict[str, Any]]:
    path = _BINANCE_DERIV_ENDPOINTS[series_name]
    url = exdata_exchanges.BINANCE_FUT + path
    period_ms = TF_MS[tf]
    chunk_span = 450 * period_ms
    ref_now = int(now_ms) if now_ms is not None else int(end_ms)
    ret_floor = ref_now - BINANCE_DERIV_RETENTION_MS
    c_start = max(int(start_ms), ret_floor)
    if c_start > end_ms:
        return []

    by_ts: Dict[int, Dict[str, Any]] = {}
    while c_start <= end_ms:
        c_end = min(int(end_ms), c_start + chunk_span - 1)
        params = {
            "symbol": symbol,
            "period": tf,
            "startTime": c_start,
            "endTime": c_end,
            "limit": 500,
        }
        try:
            rows = request_json(BINANCE_EXCHANGE, url, params=params, ttl=0.0, timeout=20)
        except exdata_errors.ExDataError as exc:
            if _is_http_400_error(exc):
                step = max(period_ms, HOUR_MS)
                c_start = min(c_end + 1, c_start + step)
                if c_start > end_ms:
                    break
                continue
            raise

        if isinstance(rows, list):
            for r in rows:
                parsed = _parse_binance_deriv_row(series_name, r)
                if parsed is not None:
                    by_ts[parsed["ts"]] = parsed
        c_start = c_end + 1

    return [by_ts[t] for t in sorted(by_ts)]


def fetch_okx_open_interest(
    tf: str,
    start_ms: int,
    end_ms: int,
    *,
    symbol: str = OKX_FUT_SYMBOL,
) -> List[Dict[str, Any]]:
    tf_ms = TF_MS[tf]
    chunk_span = 1800 * tf_ms
    by_ts: Dict[int, Dict[str, Any]] = {}
    cursor = int(start_ms)
    while cursor <= end_ms:
        chunk_end = min(int(end_ms), cursor + chunk_span - 1)
        resp = exdata_api.open_interest(
            symbol,
            timeframe=tf,
            limit=2000,
            exchange=OKX_EXCHANGE,
            market_type="futures",
            start_time=cursor,
            end_time=chunk_end,
        )
        for row in resp.get("history") or []:
            if row.get("ts") is not None:
                by_ts[int(row["ts"])] = row
        cursor = chunk_end + 1
    return [by_ts[t] for t in sorted(by_ts)]


def fetch_okx_ls_series(
    series_name: str,
    tf: str,
    start_ms: int,
    end_ms: int,
    *,
    max_pages: int = 200,
    symbol: str = OKX_FUT_SYMBOL,
    ccy: Optional[str] = None,
) -> List[Dict[str, Any]]:
    path, kind, supports_limit = _OKX_RUBIK_LS_ENDPOINTS[series_name]
    period = _OKX_PERIOD[tf]
    page_cap = 100
    by_ts: Dict[int, Dict[str, Any]] = {}
    end_cursor: Optional[int] = int(end_ms)
    resolved_ccy = ccy or symbol.split("-")[0]

    for page_idx in range(max_pages):
        params: Dict[str, Any] = {"period": period}
        if series_name == "coin_wide_account_ratio":
            params["ccy"] = resolved_ccy
        else:
            params["instId"] = symbol
        if supports_limit:
            params["limit"] = str(page_cap)
        if end_cursor is not None:
            params["end"] = str(end_cursor)

        try:
            data = exdata_exchanges.okx_check(
                request_json(OKX_EXCHANGE, exdata_exchanges.OKX + path, params=params, ttl=0.0, timeout=20),
                f"取 OKX {series_name}",
            )
        except exdata_errors.ExDataError as exc:
            # OKX rubik endpoints return HTTP 400 when `end` cursor crosses retention cutoff
            # (including page_idx == 0 during historical gap repair past 30d/60d retention).
            if _is_http_400_error(exc) and (
                page_idx > 0
                or (end_cursor is not None and end_cursor < exdata_exchanges._now_ms() - 7 * DAY_MS)
            ):
                break
            raise
        if not data:
            break

        oldest_ts: Optional[int] = None
        for r in data:
            ts = exdata_exchanges._i(r[0])
            if ts is None:
                continue
            if oldest_ts is None or ts < oldest_ts:
                oldest_ts = ts
            if ts < start_ms or ts > end_ms:
                continue
            if kind == "ratio":
                by_ts[ts] = {
                    "ts": ts,
                    "datetime": ms_to_iso(ts),
                    "long_short_ratio": exdata_exchanges._f(r[1]),
                }
            else:
                sell_v = exdata_exchanges._f(r[1])
                buy_v = exdata_exchanges._f(r[2])
                ratio = (buy_v / sell_v) if (buy_v is not None and sell_v) else None
                by_ts[ts] = {
                    "ts": ts,
                    "datetime": ms_to_iso(ts),
                    "buy_sell_ratio": ratio,
                    "buy_volume": buy_v,
                    "sell_volume": sell_v,
                }

        if oldest_ts is None:
            break
        if supports_limit and len(data) < page_cap:
            break
        if oldest_ts <= start_ms:
            break
        if end_cursor is not None and oldest_ts > end_cursor:
            break
        next_cursor = oldest_ts - 1
        if end_cursor is not None and next_cursor >= end_cursor:
            break
        end_cursor = next_cursor

    return [by_ts[t] for t in sorted(by_ts)]


def fetch_live_market_snapshots(
    assets: Sequence[CollectorAssetSpec] = DEFAULT_ASSETS,
) -> List[Dict[str, Any]]:
    targets: List[Tuple[str, str, str]] = []
    for asset in assets:
        targets.extend(
            [
                (BINANCE_EXCHANGE, "futures", asset.binance_symbol),
                (OKX_EXCHANGE, "futures", asset.okx_fut_symbol),
                (OKX_EXCHANGE, "spot", asset.okx_spot_symbol),
            ]
        )
    out: List[Dict[str, Any]] = []
    for ex_name, mt, sym in targets:
        try:
            resp = exdata_api.tickers(symbols=[sym], exchange=ex_name, market_type=mt)
            for t in resp.get("tickers") or []:
                rec = dict(t)
                rec["exchange"] = ex_name
                rec["market_type"] = mt
                out.append(rec)
        except Exception:
            # Best-effort live snapshot; never fail historical collection.
            continue
    return out


# ---------------------------------------------------------------------------
# Collector Orchestrator
# ---------------------------------------------------------------------------

def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


class SOXLDataCollector:
    """定时归集器：支持多标的、多所历史拉取、断档自动补全与周期调度。"""

    def __init__(
        self,
        store: SOXLArchiveStore,
        *,
        assets: Sequence[CollectorAssetSpec] = DEFAULT_ASSETS,
        timeframes: Sequence[str] = DEFAULT_TIMEFRAMES,
        initial_start_iso: str = DEFAULT_INITIAL_START_ISO,
        repair_internal_gaps: bool = True,
        include_market_snapshots: bool = True,
        auto_compress_hot_days: Optional[int] = None,
        compress_codec: str = "zlib",
        max_workers: int = 4,
        # Dependency injection hooks for testing
        fetch_bn_klines_fn: Callable[..., List[Dict[str, Any]]] = fetch_binance_klines,
        fetch_funding_fn: Callable[[str, str, int, int], Tuple[Optional[float], List[Dict[str, Any]]]] = fetch_funding_history,
        fetch_bn_deriv_fn: Callable[..., List[Dict[str, Any]]] = fetch_binance_derivatives_series,
        fetch_okx_oi_fn: Callable[..., List[Dict[str, Any]]] = fetch_okx_open_interest,
        fetch_okx_ls_fn: Callable[..., List[Dict[str, Any]]] = fetch_okx_ls_series,
        fetch_snapshots_fn: Callable[..., List[Dict[str, Any]]] = fetch_live_market_snapshots,
        now_ms_fn: Callable[[], int] = exdata_exchanges._now_ms,
    ) -> None:
        if not assets:
            raise ValueError("assets must not be empty")
        for tf in timeframes:
            if tf not in TF_MS:
                raise ValueError(f"Unsupported timeframe {tf!r}; expected one of {sorted(TF_MS)}")
        self.store = store
        self.assets = tuple(assets)
        self.timeframes = tuple(timeframes)
        self.initial_start_ms = parse_utc_ms(initial_start_iso)
        self.repair_internal_gaps = repair_internal_gaps
        self.include_market_snapshots = include_market_snapshots
        self.auto_compress_hot_days = auto_compress_hot_days
        self.compress_codec = compress_codec
        self.max_workers = max(1, int(max_workers))

        self._fetch_bn_klines = fetch_bn_klines_fn
        self._fetch_funding = fetch_funding_fn
        self._fetch_bn_deriv = fetch_bn_deriv_fn
        self._fetch_okx_oi = fetch_okx_oi_fn
        self._fetch_okx_ls = fetch_okx_ls_fn
        self._fetch_snapshots = fetch_snapshots_fn
        self._now_ms = now_ms_fn

        # Remember unfillable internal holes within a process lifetime
        self._checked_gaps: Set[Tuple[Any, ...]] = set()

    def _compute_tail_start(
        self,
        last_ts: Optional[int],
        *,
        step_ms: int,
        now_ms: int,
        retention_ms: Optional[int],
    ) -> int:
        if last_ts is None:
            start = self.initial_start_ms
        else:
            start = int(last_ts) - int(step_ms)
        if retention_ms is not None:
            floor = int(now_ms) - int(retention_ms)
            if start < floor:
                start = floor
        return start

    def _repair_gaps_for_stream(
        self,
        *,
        stream_key: Tuple[Any, ...],
        table: str,
        step_ms: int,
        now_ms: int,
        retention_ms: Optional[int],
        filters: Mapping[str, Any],
        fetch_range_fn: Callable[[int, int], int],
        tolerance_ms: int = 0,
    ) -> int:
        if not self.repair_internal_gaps:
            return 0
        min_ts = (int(now_ms) - int(retention_ms)) if retention_ms is not None else None
        ts_iter = self.store.iter_timestamps(
            table, min_ts=min_ts, max_ts=now_ms, **filters
        )
        gaps = self.store.find_internal_gaps(ts_iter, step_ms, tolerance_ms=tolerance_ms)
        filled = 0
        if table == "klines":
            gap_symbol = str(filters.get("symbol") or stream_key[-2])
            gap_tf = str(filters.get("timeframe") or stream_key[-1])
        else:
            gap_symbol = f"{table}:{filters.get('exchange', '')}:{filters.get('symbol', '')}"
            gap_tf = str(filters.get("timeframe") or filters.get("series") or "default")

        for g_start, g_end in gaps:
            gap_id = (*stream_key, g_start, g_end)
            if gap_id in self._checked_gaps:
                continue
            if self.store.should_skip_checked_gap(
                symbol=gap_symbol,
                timeframe=gap_tf,
                gap_start_ms=g_start,
                now_ms=now_ms,
            ):
                continue
            prev_attempts = self.store.get_checked_gap_attempts(
                symbol=gap_symbol,
                timeframe=gap_tf,
                gap_start_ms=g_start,
            )
            try:
                n_got = fetch_range_fn(g_start, g_end)
            except Exception:
                # Transient error: record attempt in SQLite without blocking next-cycle retry
                self.store.record_checked_gap(
                    symbol=gap_symbol,
                    timeframe=gap_tf,
                    gap_start_ms=g_start,
                    gap_end_ms=g_end,
                    status="error",
                    retry_after_ms=0,
                )
                raise
            filled += n_got
            # Persist checked state with exponential backoff (6h -> 12h -> ... -> 7d for unfillable holes)
            if n_got > 0:
                status = "filled"
                retry_after_ms = int(now_ms) + 24 * HOUR_MS
            else:
                status = "unfillable"
                backoff_ms = min(7 * 24 * HOUR_MS, 6 * HOUR_MS * (2 ** min(prev_attempts, 5)))
                retry_after_ms = int(now_ms) + backoff_ms
            self.store.record_checked_gap(
                symbol=gap_symbol,
                timeframe=gap_tf,
                gap_start_ms=g_start,
                gap_end_ms=g_end,
                status=status,
                retry_after_ms=retry_after_ms,
            )
            self._checked_gaps.add(gap_id)
        return filled

    def collect_once(
        self,
        *,
        now_ms: Optional[int] = None,
        mode: str = "once",
        max_workers: Optional[int] = None,
    ) -> Dict[str, Any]:
        started_ts = int(now_ms) if now_ms is not None else int(self._now_ms())
        run_id = self.store.start_run(mode=mode, started_ts=started_ts)
        eff_workers = max(1, int(max_workers if max_workers is not None else self.max_workers))

        total_rows = 0
        total_gaps_filled = 0
        streams_summary: Dict[str, Any] = {}
        errors: List[Dict[str, str]] = []
        attempted_streams = 0
        succeeded_streams = 0
        pending_tasks: List[Tuple[str, Callable[[], Tuple[int, int]]]] = []

        def _run_stream(name: str, fn: Callable[[], Tuple[int, int]]) -> None:
            pending_tasks.append((name, fn))

        def _call_bn_klines(tf: str, s: int, e: int, bn_sym: str) -> List[Dict[str, Any]]:
            if _accepts_kwarg(self._fetch_bn_klines, "symbol"):
                return self._fetch_bn_klines(tf, s, e, symbol=bn_sym)
            return self._fetch_bn_klines(tf, s, e)

        def _call_bn_deriv(
            series_name: str, tf: str, s: int, e: int, native_sym: str
        ) -> List[Dict[str, Any]]:
            if _accepts_kwarg(self._fetch_bn_deriv, "symbol"):
                return self._fetch_bn_deriv(
                    series_name, tf, s, e, now_ms=started_ts, symbol=native_sym
                )
            return self._fetch_bn_deriv(series_name, tf, s, e, now_ms=started_ts)

        def _call_okx_oi(tf: str, s: int, e: int, okx_sym: str) -> List[Dict[str, Any]]:
            if _accepts_kwarg(self._fetch_okx_oi, "symbol"):
                return self._fetch_okx_oi(tf, s, e, symbol=okx_sym)
            return self._fetch_okx_oi(tf, s, e)

        def _call_okx_ls(
            series_name: str, tf: str, s: int, e: int, okx_sym: str, asset_name: str
        ) -> List[Dict[str, Any]]:
            kwargs: Dict[str, Any] = {}
            if _accepts_kwarg(self._fetch_okx_ls, "symbol"):
                kwargs["symbol"] = okx_sym
            if _accepts_kwarg(self._fetch_okx_ls, "ccy"):
                kwargs["ccy"] = asset_name
            return self._fetch_okx_ls(series_name, tf, s, e, **kwargs)

        for asset in self.assets:
            apfx = asset.name.lower()
            bn_sym = asset.binance_symbol
            bn_native = asset.binance_native_symbol
            okx_fut = asset.okx_fut_symbol

            # 1. Binance Klines
            for tf in self.timeframes:
                step_ms = TF_MS[tf]

                def _bn_kline_task(
                    tf: str = tf, step_ms: int = step_ms, bn_sym: str = bn_sym, apfx: str = apfx
                ) -> Tuple[int, int]:
                    last_ts = self.store.get_max_ts(
                        "klines", exchange=BINANCE_EXCHANGE, symbol=bn_sym, timeframe=tf
                    )
                    start_ms = self._compute_tail_start(
                        last_ts, step_ms=step_ms, now_ms=started_ts, retention_ms=None
                    )
                    rows = _call_bn_klines(tf, start_ms, started_ts, bn_sym)
                    upserted = self.store.upsert_klines(
                        exchange=BINANCE_EXCHANGE,
                        symbol=bn_sym,
                        timeframe=tf,
                        rows=rows,
                        collected_ts=started_ts,
                    )
                    gaps_n = self._repair_gaps_for_stream(
                        stream_key=("klines", BINANCE_EXCHANGE, bn_sym, tf),
                        table="klines",
                        step_ms=step_ms,
                        now_ms=started_ts,
                        retention_ms=None,
                        filters={"exchange": BINANCE_EXCHANGE, "symbol": bn_sym, "timeframe": tf},
                        fetch_range_fn=lambda gs, ge: self.store.upsert_klines(
                            exchange=BINANCE_EXCHANGE,
                            symbol=bn_sym,
                            timeframe=tf,
                            rows=_call_bn_klines(tf, gs, ge, bn_sym),
                            collected_ts=started_ts,
                        ),
                    )
                    return upserted + gaps_n, gaps_n

                _run_stream(f"{apfx}.binance.klines.{tf}", _bn_kline_task)

            # 2. Funding Rates (Binance + OKX)
            for ex_name, sym in ((BINANCE_EXCHANGE, bn_sym), (OKX_EXCHANGE, okx_fut)):
                def _funding_task(ex_name: str = ex_name, sym: str = sym) -> Tuple[int, int]:
                    last_ts = self.store.get_max_ts("funding_rates", exchange=ex_name, symbol=sym)
                    start_ms = self._compute_tail_start(
                        last_ts, step_ms=8 * HOUR_MS, now_ms=started_ts, retention_ms=None
                    )
                    iv_h, rows = self._fetch_funding(ex_name, sym, start_ms, started_ts)
                    upserted = self.store.upsert_funding_rates(
                        exchange=ex_name,
                        symbol=sym,
                        rows=rows,
                        funding_interval_hours=iv_h,
                        collected_ts=started_ts,
                    )
                    step_ms = int(round((iv_h if iv_h else 8.0) * HOUR_MS))
                    gaps_n = self._repair_gaps_for_stream(
                        stream_key=("funding", ex_name, sym),
                        table="funding_rates",
                        step_ms=step_ms,
                        tolerance_ms=int(step_ms * 0.25),
                        now_ms=started_ts,
                        retention_ms=None,
                        filters={"exchange": ex_name, "symbol": sym},
                        fetch_range_fn=lambda gs, ge: self.store.upsert_funding_rates(
                            exchange=ex_name,
                            symbol=sym,
                            rows=self._fetch_funding(ex_name, sym, gs, ge)[1],
                            funding_interval_hours=iv_h,
                            collected_ts=started_ts,
                        ),
                    )
                    return upserted + gaps_n, gaps_n

                _run_stream(f"{apfx}.{ex_name}.funding", _funding_task)

            # 3. Binance Derivatives (OI, L/S x3, Taker)
            for tf in self.timeframes:
                step_ms = TF_MS[tf]

                def _bn_oi_task(
                    tf: str = tf, step_ms: int = step_ms, bn_sym: str = bn_sym, bn_native: str = bn_native
                ) -> Tuple[int, int]:
                    last_ts = self.store.get_max_ts(
                        "open_interest", exchange=BINANCE_EXCHANGE, symbol=bn_sym, timeframe=tf
                    )
                    start_ms = self._compute_tail_start(
                        last_ts, step_ms=step_ms, now_ms=started_ts, retention_ms=BINANCE_DERIV_RETENTION_MS
                    )
                    rows = _call_bn_deriv("open_interest", tf, start_ms, started_ts, bn_native)
                    upserted = self.store.upsert_open_interest(
                        exchange=BINANCE_EXCHANGE,
                        symbol=bn_sym,
                        timeframe=tf,
                        rows=rows,
                        collected_ts=started_ts,
                    )
                    gaps_n = self._repair_gaps_for_stream(
                        stream_key=("oi", BINANCE_EXCHANGE, bn_sym, tf),
                        table="open_interest",
                        step_ms=step_ms,
                        now_ms=started_ts,
                        retention_ms=BINANCE_DERIV_RETENTION_MS,
                        filters={"exchange": BINANCE_EXCHANGE, "symbol": bn_sym, "timeframe": tf},
                        fetch_range_fn=lambda gs, ge: self.store.upsert_open_interest(
                            exchange=BINANCE_EXCHANGE,
                            symbol=bn_sym,
                            timeframe=tf,
                            rows=_call_bn_deriv("open_interest", tf, gs, ge, bn_native),
                            collected_ts=started_ts,
                        ),
                    )
                    return upserted + gaps_n, gaps_n

                _run_stream(f"{apfx}.binance.oi.{tf}", _bn_oi_task)

                for s_name in BINANCE_LS_SERIES:
                    def _bn_ls_task(
                        tf: str = tf,
                        step_ms: int = step_ms,
                        s_name: str = s_name,
                        bn_sym: str = bn_sym,
                        bn_native: str = bn_native,
                    ) -> Tuple[int, int]:
                        last_ts = self.store.get_max_ts(
                            "long_short_ratios",
                            exchange=BINANCE_EXCHANGE,
                            symbol=bn_sym,
                            timeframe=tf,
                            series=s_name,
                        )
                        start_ms = self._compute_tail_start(
                            last_ts, step_ms=step_ms, now_ms=started_ts, retention_ms=BINANCE_DERIV_RETENTION_MS
                        )
                        rows = _call_bn_deriv(s_name, tf, start_ms, started_ts, bn_native)
                        upserted = self.store.upsert_long_short_ratios(
                            exchange=BINANCE_EXCHANGE,
                            symbol=bn_sym,
                            timeframe=tf,
                            series=s_name,
                            rows=rows,
                            collected_ts=started_ts,
                        )
                        gaps_n = self._repair_gaps_for_stream(
                            stream_key=("ls", BINANCE_EXCHANGE, bn_sym, tf, s_name),
                            table="long_short_ratios",
                            step_ms=step_ms,
                            now_ms=started_ts,
                            retention_ms=BINANCE_DERIV_RETENTION_MS,
                            filters={
                                "exchange": BINANCE_EXCHANGE,
                                "symbol": bn_sym,
                                "timeframe": tf,
                                "series": s_name,
                            },
                            fetch_range_fn=lambda gs, ge: self.store.upsert_long_short_ratios(
                                exchange=BINANCE_EXCHANGE,
                                symbol=bn_sym,
                                timeframe=tf,
                                series=s_name,
                                rows=_call_bn_deriv(s_name, tf, gs, ge, bn_native),
                                collected_ts=started_ts,
                            ),
                        )
                        return upserted + gaps_n, gaps_n

                    _run_stream(f"{apfx}.binance.ls.{s_name}.{tf}", _bn_ls_task)

                def _bn_taker_task(
                    tf: str = tf, step_ms: int = step_ms, bn_sym: str = bn_sym, bn_native: str = bn_native
                ) -> Tuple[int, int]:
                    last_ts = self.store.get_max_ts(
                        "taker_buy_sell", exchange=BINANCE_EXCHANGE, symbol=bn_sym, timeframe=tf
                    )
                    start_ms = self._compute_tail_start(
                        last_ts, step_ms=step_ms, now_ms=started_ts, retention_ms=BINANCE_DERIV_RETENTION_MS
                    )
                    rows = _call_bn_deriv("taker_buy_sell", tf, start_ms, started_ts, bn_native)
                    upserted = self.store.upsert_taker_buy_sell(
                        exchange=BINANCE_EXCHANGE,
                        symbol=bn_sym,
                        timeframe=tf,
                        rows=rows,
                        collected_ts=started_ts,
                    )
                    gaps_n = self._repair_gaps_for_stream(
                        stream_key=("taker", BINANCE_EXCHANGE, bn_sym, tf),
                        table="taker_buy_sell",
                        step_ms=step_ms,
                        now_ms=started_ts,
                        retention_ms=BINANCE_DERIV_RETENTION_MS,
                        filters={"exchange": BINANCE_EXCHANGE, "symbol": bn_sym, "timeframe": tf},
                        fetch_range_fn=lambda gs, ge: self.store.upsert_taker_buy_sell(
                            exchange=BINANCE_EXCHANGE,
                            symbol=bn_sym,
                            timeframe=tf,
                            rows=_call_bn_deriv("taker_buy_sell", tf, gs, ge, bn_native),
                            collected_ts=started_ts,
                        ),
                    )
                    return upserted + gaps_n, gaps_n

                _run_stream(f"{apfx}.binance.taker.{tf}", _bn_taker_task)

            # 4. OKX Derivatives (OI, L/S x3, Taker)
            for tf in self.timeframes:
                step_ms = TF_MS[tf]

                def _okx_oi_task(tf: str = tf, step_ms: int = step_ms, okx_fut: str = okx_fut) -> Tuple[int, int]:
                    last_ts = self.store.get_max_ts(
                        "open_interest", exchange=OKX_EXCHANGE, symbol=okx_fut, timeframe=tf
                    )
                    start_ms = self._compute_tail_start(
                        last_ts, step_ms=step_ms, now_ms=started_ts, retention_ms=OKX_DERIV_RETENTION_MS
                    )
                    rows = _call_okx_oi(tf, start_ms, started_ts, okx_fut)
                    upserted = self.store.upsert_open_interest(
                        exchange=OKX_EXCHANGE,
                        symbol=okx_fut,
                        timeframe=tf,
                        rows=rows,
                        collected_ts=started_ts,
                    )
                    gaps_n = self._repair_gaps_for_stream(
                        stream_key=("oi", OKX_EXCHANGE, okx_fut, tf),
                        table="open_interest",
                        step_ms=step_ms,
                        now_ms=started_ts,
                        retention_ms=OKX_DERIV_RETENTION_MS,
                        filters={"exchange": OKX_EXCHANGE, "symbol": okx_fut, "timeframe": tf},
                        fetch_range_fn=lambda gs, ge: self.store.upsert_open_interest(
                            exchange=OKX_EXCHANGE,
                            symbol=okx_fut,
                            timeframe=tf,
                            rows=_call_okx_oi(tf, gs, ge, okx_fut),
                            collected_ts=started_ts,
                        ),
                    )
                    return upserted + gaps_n, gaps_n

                _run_stream(f"{apfx}.okx.oi.{tf}", _okx_oi_task)

                for s_name in OKX_LS_SERIES:
                    # OKX /rubik/stat/contracts/long-short-account-ratio only supports 5m, 1H, 1D.
                    if s_name == "coin_wide_account_ratio" and tf not in ("5m", "1h", "1d"):
                        continue

                    def _okx_ls_task(
                        tf: str = tf,
                        step_ms: int = step_ms,
                        s_name: str = s_name,
                        okx_fut: str = okx_fut,
                        asset_name: str = asset.name,
                    ) -> Tuple[int, int]:
                        last_ts = self.store.get_max_ts(
                            "long_short_ratios",
                            exchange=OKX_EXCHANGE,
                            symbol=okx_fut,
                            timeframe=tf,
                            series=s_name,
                        )
                        start_ms = self._compute_tail_start(
                            last_ts, step_ms=step_ms, now_ms=started_ts, retention_ms=OKX_DERIV_RETENTION_MS
                        )
                        rows = _call_okx_ls(s_name, tf, start_ms, started_ts, okx_fut, asset_name)
                        upserted = self.store.upsert_long_short_ratios(
                            exchange=OKX_EXCHANGE,
                            symbol=okx_fut,
                            timeframe=tf,
                            series=s_name,
                            rows=rows,
                            collected_ts=started_ts,
                        )
                        gaps_n = self._repair_gaps_for_stream(
                            stream_key=("ls", OKX_EXCHANGE, okx_fut, tf, s_name),
                            table="long_short_ratios",
                            step_ms=step_ms,
                            now_ms=started_ts,
                            retention_ms=OKX_DERIV_RETENTION_MS,
                            filters={
                                "exchange": OKX_EXCHANGE,
                                "symbol": okx_fut,
                                "timeframe": tf,
                                "series": s_name,
                            },
                            fetch_range_fn=lambda gs, ge: self.store.upsert_long_short_ratios(
                                exchange=OKX_EXCHANGE,
                                symbol=okx_fut,
                                timeframe=tf,
                                series=s_name,
                                rows=_call_okx_ls(s_name, tf, gs, ge, okx_fut, asset_name),
                                collected_ts=started_ts,
                            ),
                        )
                        return upserted + gaps_n, gaps_n

                    _run_stream(f"{apfx}.okx.ls.{s_name}.{tf}", _okx_ls_task)

                def _okx_taker_task(
                    tf: str = tf, step_ms: int = step_ms, okx_fut: str = okx_fut, asset_name: str = asset.name
                ) -> Tuple[int, int]:
                    last_ts = self.store.get_max_ts(
                        "taker_buy_sell", exchange=OKX_EXCHANGE, symbol=okx_fut, timeframe=tf
                    )
                    start_ms = self._compute_tail_start(
                        last_ts, step_ms=step_ms, now_ms=started_ts, retention_ms=OKX_DERIV_RETENTION_MS
                    )
                    rows = _call_okx_ls("taker_buy_sell", tf, start_ms, started_ts, okx_fut, asset_name)
                    upserted = self.store.upsert_taker_buy_sell(
                        exchange=OKX_EXCHANGE,
                        symbol=okx_fut,
                        timeframe=tf,
                        rows=rows,
                        collected_ts=started_ts,
                    )
                    gaps_n = self._repair_gaps_for_stream(
                        stream_key=("taker", OKX_EXCHANGE, okx_fut, tf),
                        table="taker_buy_sell",
                        step_ms=step_ms,
                        now_ms=started_ts,
                        retention_ms=OKX_DERIV_RETENTION_MS,
                        filters={"exchange": OKX_EXCHANGE, "symbol": okx_fut, "timeframe": tf},
                        fetch_range_fn=lambda gs, ge: self.store.upsert_taker_buy_sell(
                            exchange=OKX_EXCHANGE,
                            symbol=okx_fut,
                            timeframe=tf,
                            rows=_call_okx_ls("taker_buy_sell", tf, gs, ge, okx_fut, asset_name),
                            collected_ts=started_ts,
                        ),
                    )
                    return upserted + gaps_n, gaps_n

                _run_stream(f"{apfx}.okx.taker.{tf}", _okx_taker_task)

        # 5. Best-effort live market snapshots (ticker/basis/spread)
        if self.include_market_snapshots:
            def _snapshots_task() -> Tuple[int, int]:
                if _accepts_kwarg(self._fetch_snapshots, "assets"):
                    snap_rows = self._fetch_snapshots(assets=self.assets)
                else:
                    snap_rows = self._fetch_snapshots()
                snap_count = self.store.upsert_market_snapshots(snap_rows)
                return snap_count, 0

            _run_stream("market_snapshots", _snapshots_task)

        # P1-09: Execute queued streams with bounded concurrency (max_workers controllable)
        attempted_streams = len(pending_tasks)
        if eff_workers <= 1 or len(pending_tasks) <= 1:
            for name, fn in pending_tasks:
                try:
                    upserted, gaps_n = fn()
                    total_rows += upserted
                    total_gaps_filled += gaps_n
                    succeeded_streams += 1
                    streams_summary[name] = {"ok": True, "rows": upserted, "gaps_filled": gaps_n}
                except Exception as exc:
                    errors.append({"stream": name, "error": f"{type(exc).__name__}: {exc}"})
                    streams_summary[name] = {"ok": False, "error": str(exc)}
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                fut_to_name = {pool.submit(fn): name for name, fn in pending_tasks}
                for fut in concurrent.futures.as_completed(fut_to_name):
                    name = fut_to_name[fut]
                    try:
                        upserted, gaps_n = fut.result()
                        total_rows += upserted
                        total_gaps_filled += gaps_n
                        succeeded_streams += 1
                        streams_summary[name] = {"ok": True, "rows": upserted, "gaps_filled": gaps_n}
                    except Exception as exc:
                        errors.append({"stream": name, "error": f"{type(exc).__name__}: {exc}"})
                        streams_summary[name] = {"ok": False, "error": str(exc)}

        compression_summary: Optional[Dict[str, Any]] = None
        if self.auto_compress_hot_days is not None:
            try:
                compression_summary = self.store.compress_cold_data(
                    hot_days=int(self.auto_compress_hot_days),
                    now_ms=started_ts,
                    codec=self.compress_codec,
                    vacuum=False,
                )
            except Exception as exc:
                errors.append({"stream": "cold_compression", "error": f"{type(exc).__name__}: {exc}"})

        finished_ts = int(self._now_ms()) if now_ms is None else started_ts
        if not errors:
            status = "ok"
        elif succeeded_streams > 0:
            status = "partial"
        else:
            status = "failed"

        summary = {
            "run_id": run_id,
            "ok": status in ("ok", "partial"),
            "status": status,
            "mode": mode,
            "started_ts": started_ts,
            "started_iso": ms_to_iso(started_ts),
            "finished_ts": finished_ts,
            "finished_iso": ms_to_iso(finished_ts),
            "rows_upserted": total_rows,
            "gaps_filled": total_gaps_filled,
            "attempted_streams": attempted_streams,
            "succeeded_streams": succeeded_streams,
            "error_count": len(errors),
            "errors": errors,
            "streams": streams_summary,
        }
        if compression_summary is not None:
            summary["compression"] = compression_summary
        self.store.finish_run(
            run_id,
            status=status,
            finished_ts=finished_ts,
            rows_upserted=total_rows,
            gaps_filled=total_gaps_filled,
            errors=errors,
            summary=summary,
        )
        return summary

    def run_daemon(
        self,
        *,
        interval_seconds: int = 1800,
        align_to_interval: bool = True,
        alignment_offset_seconds: int = 15,
        max_cycles: Optional[int] = None,
        stop_event: Optional[threading.Event] = None,
        on_cycle: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> List[Dict[str, Any]]:
        """Run collector periodically; immediately catches up any downtime on start."""
        interval = max(10, int(interval_seconds))
        ev = stop_event or threading.Event()
        results: List[Dict[str, Any]] = []
        cycles = 0

        while not ev.is_set():
            res = self.collect_once(mode="daemon")
            results.append(res)
            if on_cycle is not None:
                on_cycle(res)
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                break

            now_s = time.time()
            if align_to_interval:
                next_slot = ((int(now_s) // interval) + 1) * interval + int(alignment_offset_seconds)
                wait_s = max(1.0, next_slot - now_s)
            else:
                wait_s = float(interval)
            deadline = now_s + wait_s
            while not ev.is_set():
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                # Sleep in <=1s slices so Windows Python processes SIGINT/Ctrl+C promptly.
                if ev.wait(timeout=min(1.0, remaining)):
                    break
        return results
