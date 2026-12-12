# -*- coding: utf-8 -*-
"""Read-only evidence bundle builder for post-market AI review (Module 6 §3.6.2).

Strictly read-only:
- Never writes to ``exbot_state.sqlite``, ``telemetry.db``, or ``self_audit.db``.
- Inherits ``live (dry_run=0)`` vs ``sandbox (dry_run=1)`` physical isolation.
- Uses millisecond ``ts_ms`` exclusively for 4h holding cohorts.
- Redacts all secrets from YAML snapshots and computes ``config_sha256`` plus
  a flattened numeric parameter whitelist.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, InvalidOperation
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import yaml

from ..review import (
    CANONICAL_FILL_ROLES,
    ReviewReport,
    _load_audit_events,
    _load_self_audit_events,
    _load_telemetry_data,
)

__all__ = [
    "HOLDING_BUCKETS",
    "build_evidence_bundle",
    "classify_holding_bucket",
    "load_redacted_config_snapshot",
]

logger = logging.getLogger(__name__)

# 4h holding cohort buckets (all boundaries strictly in milliseconds)
HOLDING_BUCKETS: Tuple[str, ...] = (
    "<4h",
    "4h_24h",
    "1d_3d",
    "3d_7d",
    "over_7d",
)

_MS_4H: int = 4 * 3_600_000
_MS_24H: int = 24 * 3_600_000
_MS_3D: int = 3 * 86_400_000
_MS_7D: int = 7 * 86_400_000

_SENSITIVE_KEY_MARKERS: Tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "passphrase",
    "token",
    "password",
    "private_key",
    "privatekey",
    "webhook",
    "auth_key",
)


def classify_holding_bucket(duration_ms: int) -> str:
    """Classify a holding duration in milliseconds into 4h-aligned buckets."""
    dur = max(0, int(duration_ms))
    if dur < _MS_4H:
        return "<4h"
    if dur < _MS_24H:
        return "4h_24h"
    if dur < _MS_3D:
        return "1d_3d"
    if dur < _MS_7D:
        return "3d_7d"
    return "over_7d"


def _is_sensitive_key(key: str) -> bool:
    low = str(key or "").strip().lower()
    return any(marker in low for marker in _SENSITIVE_KEY_MARKERS)


def _redact_obj(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if _is_sensitive_key(ks):
                out[ks] = "[REDACTED]"
            else:
                out[ks] = _redact_obj(v)
        return out
    if isinstance(obj, list):
        return [_redact_obj(item) for item in obj]
    return obj


def _flatten_numeric_params(
    obj: Any,
    prefix: str = "",
    out: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    if out is None:
        out = {}
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if _is_sensitive_key(ks):
                continue
            path = f"{prefix}.{ks}" if prefix else ks
            _flatten_numeric_params(v, path, out)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, Mapping):
                # Prefer semantic identifier if present, else index
                ident = item.get("strategy_id") or item.get("id") or item.get("name") or str(idx)
                path = f"{prefix}[{ident}]" if prefix else f"[{ident}]"
                _flatten_numeric_params(item, path, out)
    elif isinstance(obj, bool):
        return out
    elif isinstance(obj, (int, float)):
        fval = float(obj)
        if math.isfinite(fval) and prefix:
            out[prefix] = fval
    elif isinstance(obj, str) and prefix:
        s = obj.strip()
        if s and s != "[REDACTED]":
            try:
                fval = float(s)
                if math.isfinite(fval):
                    out[prefix] = fval
            except ValueError:
                pass
    return out


def load_redacted_config_snapshot(
    config_path: Optional[Union[str, Path]],
) -> Dict[str, Any]:
    """Read-only YAML snapshot with automatic secret redaction, sha256, and numeric whitelist."""
    if config_path is None:
        return {
            "available": False,
            "path": None,
            "config_sha256": None,
            "redacted": {},
            "parameters": {},
        }
    p = Path(config_path)
    if not p.is_file():
        return {
            "available": False,
            "path": str(p),
            "config_sha256": None,
            "redacted": {},
            "parameters": {},
        }
    try:
        raw_text = p.read_text(encoding="utf-8")
        loaded = yaml.safe_load(raw_text)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load YAML config snapshot %s: %s", p, exc)
        return {
            "available": False,
            "path": str(p),
            "config_sha256": None,
            "redacted": {},
            "parameters": {},
            "error": str(exc),
        }

    if not isinstance(loaded, Mapping):
        loaded = {}
    redacted = _redact_obj(loaded)
    canonical = json.dumps(redacted, ensure_ascii=False, sort_keys=True, default=str)
    sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    params = _flatten_numeric_params(redacted)
    return {
        "available": True,
        "path": str(p),
        "config_sha256": sha256,
        "redacted": redacted,
        "parameters": params,
    }


def _dec_or_none(val: Any) -> Optional[Decimal]:
    if val is None or isinstance(val, bool):
        return None
    try:
        d = Decimal(str(val).strip())
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def _opt_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _build_holding_cohorts(trade_fills: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Pair ENTRY and exit fills by intent_id using ts_ms and bucket into HOLDING_BUCKETS."""
    entry_ts_by_intent: Dict[str, int] = {}
    for fill in trade_fills:
        role = str(fill.get("fill_role") or "").strip().upper()
        iid = str(fill.get("intent_id") or "").strip()
        ts_ms = fill.get("ts_ms")
        if role == "ENTRY" and iid and ts_ms is not None:
            t_i = int(ts_ms)
            prev = entry_ts_by_intent.get(iid)
            if prev is None or t_i < prev:
                entry_ts_by_intent[iid] = t_i

    buckets: Dict[str, Dict[str, Any]] = {
        b: {"count": 0, "wins": 0, "losses": 0, "net_pnl_quote": Decimal("0")}
        for b in HOLDING_BUCKETS
    }
    for fill in trade_fills:
        role = str(fill.get("fill_role") or "").strip().upper()
        if role == "ENTRY":
            continue
        iid = str(fill.get("intent_id") or "").strip()
        ts_ms = fill.get("ts_ms")
        if not iid or ts_ms is None or iid not in entry_ts_by_intent:
            continue
        duration_ms = int(ts_ms) - entry_ts_by_intent[iid]
        bucket = classify_holding_bucket(duration_ms)
        st = buckets[bucket]
        st["count"] += 1
        pnl = _dec_or_none(fill.get("realized_pnl_net"))
        if pnl is None:
            pnl = _dec_or_none(fill.get("realized_pnl_gross"))
        if pnl is not None:
            st["net_pnl_quote"] += pnl
            if pnl > Decimal("0"):
                st["wins"] += 1
            elif pnl < Decimal("0"):
                st["losses"] += 1

    return {
        b: {
            "count": st["count"],
            "wins": st["wins"],
            "losses": st["losses"],
            "net_pnl_quote": str(st["net_pnl_quote"]),
        }
        for b, st in buckets.items()
    }


def _build_exit_role_breakdown(trade_fills: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fill in trade_fills:
        role = str(fill.get("fill_role") or "UNKNOWN").strip().upper()
        grouped[role].append(fill)

    roles = list(CANONICAL_FILL_ROLES) + sorted(
        r for r in grouped.keys() if r not in CANONICAL_FILL_ROLES
    )
    out: Dict[str, Dict[str, Any]] = {}
    for role in roles:
        rows = grouped.get(role, [])
        slips = [v for v in (_opt_float(r.get("slippage_bps")) for r in rows) if v is not None]
        net_pnl = Decimal("0")
        for r in rows:
            p = _dec_or_none(r.get("realized_pnl_net"))
            if p is not None:
                net_pnl += p
        out[role] = {
            "count": len(rows),
            "net_pnl_quote": str(net_pnl),
            "p50_slippage_bps": round(_percentile(slips, 50.0), 3) if slips else None,
            "p95_slippage_bps": round(_percentile(slips, 95.0), 3) if slips else None,
        }
    return out


def build_evidence_bundle(
    report: ReviewReport,
    *,
    state_db: Optional[Union[str, Path]] = None,
    telemetry_db: Optional[Union[str, Path]] = None,
    audit_db: Optional[Union[str, Path]] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, evidence-ID-tagged bundle for post-market AI review."""
    # Inherit live/sandbox physical isolation from review.py:
    # When report.dry_run is None (--dry-run all), prefer LIVE (False) if present, else SANDBOX (True).
    if report.dry_run is not None:
        effective_dry_run = bool(report.dry_run)
    else:
        by_dr = report.sections.get("by_dry_run")
        if isinstance(by_dr, Mapping) and "live" in by_dr:
            effective_dry_run = False
        elif isinstance(by_dr, Mapping) and "sandbox" in by_dr:
            effective_dry_run = True
        else:
            effective_dry_run = False

    account_filter = None if report.account_scope in ("all", "", "*") else report.account_scope

    telemetry = _load_telemetry_data(
        telemetry_db,
        start_ts_ms=report.window_start_ts_ms,
        end_ts_ms=report.window_end_ts_ms,
        account_filter=account_filter,
        dry_run=effective_dry_run,
    )
    audit_events = _load_audit_events(
        state_db,
        start_ts_ms=report.window_start_ts_ms,
        end_ts_ms=report.window_end_ts_ms,
        account_filter=account_filter,
        dry_run=effective_dry_run,
    )
    self_audit_events = _load_self_audit_events(
        audit_db,
        start_ts_ms=report.window_start_ts_ms,
        end_ts_ms=report.window_end_ts_ms,
        account_filter=account_filter,
    )

    trade_fills = telemetry.get("trade_fills", [])
    funding_payments = telemetry.get("funding_payments", [])
    exchange_pnl_rows = telemetry.get("exchange_order_pnl", [])

    all_slips = [v for v in (_opt_float(f.get("slippage_bps")) for f in trade_fills) if v is not None]
    funding_total = sum(
        (_dec_or_none(fp.get("payment_quote")) or Decimal("0") for fp in funding_payments),
        Decimal("0"),
    )

    # Evidence items with stable evidence IDs (pnl:<id>, audit:<id>)
    exchange_pnl_items: List[Dict[str, Any]] = []
    for idx, row in enumerate(exchange_pnl_rows[:100]):
        rid = row.get("id")
        ev_id = f"pnl:{rid}" if rid is not None else f"pnl:{row.get('exchange_order_id') or idx}"
        exchange_pnl_items.append(
            {
                "evidence_id": ev_id,
                "exchange_order_id": row.get("exchange_order_id"),
                "symbol": row.get("symbol"),
                "strategy_id": row.get("strategy_id"),
                "reported_net_pnl": row.get("reported_net_pnl"),
                "local_net_pnl": row.get("local_net_pnl"),
                "pnl_diff_quote": row.get("pnl_diff_quote"),
                "reported_fee_quote": row.get("reported_fee_quote"),
                "reported_funding_quote": row.get("reported_funding_quote"),
                "slippage_bps": row.get("slippage_bps"),
                "fetched_ts_ms": row.get("fetched_ts_ms"),
            }
        )

    audit_items: List[Dict[str, Any]] = []
    for idx, ev in enumerate(audit_events[:100]):
        rid = ev.get("id")
        ev_id = f"audit:{rid}" if rid is not None else f"audit:ae_{idx}"
        audit_items.append(
            {
                "evidence_id": ev_id,
                "source": "audit_events",
                "ts_ms": ev.get("ts_ms"),
                "account_id": ev.get("account_id"),
                "event_type": ev.get("event_type"),
                "intent_id": ev.get("intent_id"),
            }
        )
    for idx, ev in enumerate(self_audit_events[:100]):
        rid = ev.get("id")
        ev_id = f"audit:sa_{rid}" if rid is not None else f"audit:sa_idx_{idx}"
        audit_items.append(
            {
                "evidence_id": ev_id,
                "source": "self_audit_events",
                "ts_ms": ev.get("ts_ms"),
                "account_id": ev.get("account_id"),
                "level": ev.get("level"),
                "rule_id": ev.get("rule_id"),
                "scope": ev.get("scope"),
                "message": str(ev.get("message") or "")[:300],
            }
        )

    config_snapshot = load_redacted_config_snapshot(config_path)

    exe_sec = report.sections.get("execution", {})
    mod_sec = report.sections.get("model", {})
    stab_sec = report.sections.get("stability", {})

    raw_sig_dev = exe_sec.get("signal_bar_deviation")
    sig_dev_summary: Dict[str, Any] = {}
    signal_bar_deviation_items: List[Dict[str, Any]] = []
    if isinstance(raw_sig_dev, Mapping):
        sig_dev_summary = {
            "timeframe_ms": raw_sig_dev.get("timeframe_ms"),
            "total_fills": raw_sig_dev.get("total_fills", 0),
            "matched_fills": raw_sig_dev.get("matched_fills", 0),
            "unmatched_fills": raw_sig_dev.get("unmatched_fills", 0),
            "coverage_pct": raw_sig_dev.get("coverage_pct"),
            "avg_slippage_bps": raw_sig_dev.get("avg_slippage_bps"),
            "p50_slippage_bps": raw_sig_dev.get("p50_slippage_bps"),
            "p95_slippage_bps": raw_sig_dev.get("p95_slippage_bps"),
            "avg_latency_sec": raw_sig_dev.get("avg_latency_sec"),
            "p95_latency_sec": raw_sig_dev.get("p95_latency_sec"),
            "latency_samples": raw_sig_dev.get("latency_samples", 0),
            "by_role": raw_sig_dev.get("by_role", {}),
            "status": raw_sig_dev.get("status", "NO_DATA"),
        }
        top_items = raw_sig_dev.get("top_worst_deviations")
        if isinstance(top_items, list):
            for idx, item in enumerate(top_items[:50]):
                if not isinstance(item, Mapping):
                    continue
                ev_id = str(item.get("evidence_id") or "").strip()
                if not ev_id:
                    fid = item.get("fill_id")
                    ev_id = f"dev:{fid}" if fid is not None else f"dev:{item.get('order_id') or idx}"
                signal_bar_deviation_items.append(
                    {
                        "evidence_id": ev_id,
                        "fill_id": item.get("fill_id"),
                        "order_id": item.get("order_id"),
                        "symbol": item.get("symbol"),
                        "strategy_id": item.get("strategy_id"),
                        "fill_role": item.get("fill_role"),
                        "side": item.get("side"),
                        "fill_ts_ms": item.get("fill_ts_ms"),
                        "bar_close_ts_ms": item.get("bar_close_ts_ms"),
                        "ref_close": item.get("ref_close"),
                        "fill_price": item.get("fill_price"),
                        "slippage_bps": item.get("slippage_bps"),
                        "latency_ms": item.get("latency_ms"),
                        "latency_sec": item.get("latency_sec"),
                        "source": item.get("source"),
                    }
                )

    return {
        "window": {
            "start_ts_ms": report.window_start_ts_ms,
            "end_ts_ms": report.window_end_ts_ms,
            "account_scope": report.account_scope,
            "dry_run": effective_dry_run,
        },
        "facts": {
            "performance": mod_sec.get("performance", {}),
            "slippage_p50_bps": round(_percentile(all_slips, 50.0), 3) if all_slips else None,
            "slippage_p95_bps": round(_percentile(all_slips, 95.0), 3) if all_slips else None,
            "maker_ratio": exe_sec.get("maker_ratio", {}),
            "cost_attribution": exe_sec.get("cost_attribution", {}),
            "funding_total_quote": str(funding_total),
            "exchange_pnl_reconciliation": exe_sec.get("exchange_pnl_reconciliation", {}),
            "signal_bar_deviation": sig_dev_summary,
            "stability_summary": {
                "heartbeat_availability_pct": stab_sec.get("heartbeat_availability_pct"),
                "rate_limit_429_total": stab_sec.get("rate_limit_429_total"),
                "incident_events": stab_sec.get("incident_events", {}),
            },
        },
        "holding_cohorts": _build_holding_cohorts(trade_fills),
        "exit_role_breakdown": _build_exit_role_breakdown(trade_fills),
        "exchange_pnl_items": exchange_pnl_items,
        "signal_bar_deviation_items": signal_bar_deviation_items,
        "audit_items": audit_items,
        "alerts": [
            {"evidence_id": f"alert:{i}", **a.to_dict()}
            for i, a in enumerate(report.alerts)
        ],
        "config_snapshot": {
            "available": config_snapshot["available"],
            "path": config_snapshot["path"],
            "config_sha256": config_snapshot["config_sha256"],
            "parameters": config_snapshot["parameters"],
        },
        "coverage": {
            "trade_fills_count": len(trade_fills),
            "funding_payments_count": len(funding_payments),
            "exchange_order_pnl_count": len(exchange_pnl_rows),
            "signal_bar_deviation_matched_count": int(sig_dev_summary.get("matched_fills") or 0),
            "audit_events_count": len(audit_events),
            "self_audit_events_count": len(self_audit_events),
            "config_available": config_snapshot["available"],
        },
    }
