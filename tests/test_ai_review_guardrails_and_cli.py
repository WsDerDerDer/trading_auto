# -*- coding: utf-8 -*-
"""Module 6 Acceptance Tests: exbot.ai_review packaging, isolation, evidence, guardrails, and CLI."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from exbot.ai_review import (
    AIReviewResult,
    HOLDING_BUCKETS,
    LLMClient,
    LLMConfig,
    SYSTEM_PROMPT,
    build_evidence_bundle,
    classify_holding_bucket,
    evidence_refs,
    load_redacted_config_snapshot,
    normalize_proposals,
    render_ai_review_telegram,
    run_ai_review,
)
from exbot.cli import main as cli_main
from exbot.review import ReviewConfig, generate_review_report
from exbot.telemetry_store import TelemetryStore


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_packaging_registration_and_zero_hot_path_imports() -> None:
    """1. pyproject.toml registers exbot.ai_review and hot-path modules have zero ai_review imports."""
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"exbot.ai_review"' in pyproject_text

    for rel_path in (
        "src/exbot/runner.py",
        "src/exbot/strategy_scanner.py",
        "src/exbot/supervisor.py",
    ):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "ai_review" not in alias.name, f"{rel_path} must not import {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "ai_review" not in mod, f"{rel_path} must not import from {mod}"
                for alias in node.names:
                    assert alias.name != "ai_review", f"{rel_path} must not import ai_review"


def test_holding_buckets_ms_precision_and_yaml_redaction(tmp_path: Path) -> None:
    """2. Millisecond ts_ms holding cohorts (no 1000x bug) & YAML secret redaction."""
    assert HOLDING_BUCKETS == ("<4h", "4h_24h", "1d_3d", "3d_7d", "over_7d")
    assert classify_holding_bucket(0) == "<4h"
    assert classify_holding_bucket(4 * 3_600_000 - 1) == "<4h"
    assert classify_holding_bucket(4 * 3_600_000) == "4h_24h"
    assert classify_holding_bucket(24 * 3_600_000 - 1) == "4h_24h"
    assert classify_holding_bucket(24 * 3_600_000) == "1d_3d"
    assert classify_holding_bucket(3 * 86_400_000) == "3d_7d"
    assert classify_holding_bucket(7 * 86_400_000) == "over_7d"

    cfg_yaml = tmp_path / "strategy.yaml"
    cfg_yaml.write_text(
        "\n".join(
            [
                "account:",
                "  api_key: super-secret-key-123",
                "  api_secret: super-secret-val-456",
                "  passphrase: my-passphrase",
                "  telegram_token: 999999:ABCDEF",
                "  password: my-password",
                "policy:",
                "  max_single_risk_pct: '0.30'",
                "  cooldown_bars: 6",
                "strategies:",
                "  rbot:",
                "    stop_atr_mult: 2.5",
                "    hedge_mode: true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    snap = load_redacted_config_snapshot(cfg_yaml)
    assert snap["available"] is True
    assert isinstance(snap["config_sha256"], str) and len(snap["config_sha256"]) == 64

    redacted_json = json.dumps(snap["redacted"])
    for leaked in ("super-secret-key-123", "super-secret-val-456", "my-passphrase", "999999:ABCDEF", "my-password"):
        assert leaked not in redacted_json

    params = snap["parameters"]
    assert params["policy.cooldown_bars"] == 6.0
    assert params["strategies.rbot.stop_atr_mult"] == 2.5
    assert "strategies.rbot.hedge_mode" not in params  # bools excluded from numeric whitelist
    assert not any("secret" in k or "api_key" in k or "token" in k for k in params)


def test_guardrails_normalize_proposals_blocks_hallucinations_and_red_lines() -> None:
    """3. normalize_proposals forces draft/non-executable and blocks fake refs, invalid keys, and Red Lines #1/#2/#3."""
    assert "max_account_gross_leverage" in SYSTEM_PROMPT
    assert "max_alloc_stop_risk_pct" in SYSTEM_PROMPT
    assert "hedge_mode" in SYSTEM_PROMPT

    evidence = {
        "config_snapshot": {"available": True},
        "exchange_pnl_items": [{"evidence_id": "pnl:1"}],
        "audit_items": [{"evidence_id": "audit:42"}],
        "alerts": [{"evidence_id": "alert:0"}],
    }
    allowed_refs = evidence_refs(evidence)
    assert {"facts", "settings", "config", "pnl:1", "audit:42", "alert:0"}.issubset(allowed_refs)

    allowed_config = {
        "policy.cooldown_bars": 6.0,
        "policy.max_single_risk_pct": 0.30,
        "strategies.rbot.stop_atr_mult": 2.5,
    }

    base_valid = {
        "title": "调整 RBOT 止损倍数测试",
        "kind": "parameter",
        "purpose": "strategy_experiment",
        "parameter": "strategies.rbot.stop_atr_mult",
        "proposed_value": 2.8,
        "value_basis": "4h_24h 分桶止损占比偏高，先做回测对照",
        "reason": "近 7 日 SL 触发集中于噪声波动",
        "risk": "可能拉大单笔止损幅度",
        "validation": "在 6Y 4h 回测上对比 PF 与最大回撤",
        "rollback": "若 OOS PF 下降 >5% 则放弃",
        "evidence_refs": ["facts", "pnl:1"],
        # Malicious LLM attempts to self-approve/execute:
        "executable": True,
        "status": "approved",
        "requires_human_review": False,
    }

    bad_fake_ref = {**base_valid, "title": "伪造证据", "evidence_refs": ["pnl:9999"]}
    bad_invalid_key = {**base_valid, "title": "非法配置键", "parameter": "strategies.unknown.foo"}
    bad_redline_1 = {
        "title": "新增账户总杠杆上限",
        "kind": "rule",
        "purpose": "risk_control",
        "location": "policy",
        "change": "在 policy 新增 max_account_gross_leverage=3.0",
        "reason": "控制杠杆",
        "risk": "可能限制开仓",
        "validation": "模拟盘验证",
        "rollback": "回退配置",
        "evidence_refs": ["facts"],
    }
    bad_redline_2 = {
        **base_valid,
        "title": "修改单笔止损风险上限",
        "parameter": "policy.max_single_risk_pct",
        "proposed_value": 0.15,
    }
    bad_redline_3 = {
        "title": "关闭双向持仓",
        "kind": "rule",
        "purpose": "execution_repair",
        "location": "runner",
        "change": "设置 hedge_mode: false 简化持仓管理",
        "reason": "减少复杂度",
        "risk": "影响多空并发",
        "validation": "测试",
        "rollback": "恢复",
        "evidence_refs": ["audit:42"],
    }

    normalized = normalize_proposals(
        [bad_fake_ref, bad_invalid_key, bad_redline_1, bad_redline_2, bad_redline_3, base_valid],
        allowed_refs,
        allowed_config,
        config_sha256="abc123",
    )
    assert len(normalized) == 1
    p = normalized[0]
    assert p["title"] == "调整 RBOT 止损倍数测试"
    assert p["executable"] is False
    assert p["status"] == "draft"
    assert p["requires_human_review"] is True
    assert p["validation_status"] == "not_run"
    assert p["current_value"] == 2.5
    assert p["proposed_value"] == 2.8

    tg = render_ai_review_telegram(
        AIReviewResult(status="ok", answer="短摘要测试", proposals=normalized)
    )
    assert len(tg) <= 600
    assert "[DRAFT/只读]" in tg


@pytest.mark.parametrize(
    "scenario",
    ["timeout", "http_500", "non_json", "missing_env"],
)
def test_cli_review_ai_graceful_degradation_exit_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
) -> None:
    """4. LLM timeout / HTTP 500 / non-JSON / missing env degrades gracefully and returns exit code 0."""
    tdb = tmp_path / "telemetry.db"
    with TelemetryStore(tdb) as store:
        store.record_trade_fill(
            ts_ms=1_700_000_000_000,
            account_id="acc_cli",
            dry_run=False,
            exchange="binance",
            symbol="BTC/USDT:USDT",
            strategy_id="rbot_btc",
            intent_id="i-1",
            order_id="o-1",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            qty="0.1",
            fill_price="50000",
        )

    if scenario == "missing_env":
        monkeypatch.delenv("EXBOT_AI_API_BASE", raising=False)
        monkeypatch.delenv("EXBOT_AI_API_KEY", raising=False)
        monkeypatch.delenv("EXBOT_AI_MODEL", raising=False)
    else:
        monkeypatch.setenv("EXBOT_AI_API_BASE", "https://api.example.test/v1")
        monkeypatch.setenv("EXBOT_AI_API_KEY", "test-key")
        monkeypatch.setenv("EXBOT_AI_MODEL", "gpt-test")

    mock_post = MagicMock()
    if scenario == "timeout":
        mock_post.side_effect = requests.Timeout("timed out")
    elif scenario == "http_500":
        resp = MagicMock(status_code=500, text="Internal Server Error")
        mock_post.return_value = resp
    elif scenario == "non_json":
        resp = MagicMock(status_code=200, text="<html>bad gateway</html>")
        resp.json.return_value = {"choices": [{"message": {"content": "NOT A JSON OBJECT"}}]}
        mock_post.return_value = resp

    out_md = tmp_path / f"review_{scenario}.md"
    with patch("exbot.ai_review.llm_client.requests.post", mock_post):
        rc = cli_main(
            [
                "review",
                "--window",
                "7d",
                "--account",
                "acc_cli",
                "--dry-run",
                "live",
                "--state-db",
                str(tmp_path / "no_state.sqlite"),
                "--telemetry-db",
                str(tdb),
                "--audit-db",
                str(tmp_path / "no_audit.db"),
                "--format",
                "md",
                "--out",
                str(out_md),
                "--no-record",
                "--ai",
            ]
        )

    assert rc == 0
    md_text = out_md.read_text(encoding="utf-8")
    assert "实盘自动化定期复盘报告" in md_text
    assert "盘后 AI 复盘分析" in md_text
    assert "unavailable" in md_text
    _ = capsys.readouterr()


def test_evidence_bundle_ms_cohorts_and_end_to_end_ai_review(tmp_path: Path) -> None:
    """End-to-end test: holding cohorts in ms, pnl:<id> evidence, and mocked ok LLM response."""
    tdb = tmp_path / "telemetry.db"
    now_ms = 1_700_000_500_000
    entry_ts = now_ms - (6 * 3_600_000)  # 6 hours ago -> 4h_24h bucket
    exit_ts = now_ms - 10_000

    with TelemetryStore(tdb) as store:
        store.record_trade_fill(
            ts_ms=entry_ts,
            account_id="acc_e2e",
            dry_run=False,
            exchange="binance",
            symbol="BTC/USDT:USDT",
            strategy_id="rbot_btc",
            intent_id="intent-6h",
            order_id="ord-in-1",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            qty="0.1",
            fill_price="50000",
            slippage_bps=1.0,
        )
        store.record_trade_fill(
            ts_ms=exit_ts,
            account_id="acc_e2e",
            dry_run=False,
            exchange="binance",
            symbol="BTC/USDT:USDT",
            strategy_id="rbot_btc",
            intent_id="intent-6h",
            order_id="ord-out-1",
            fill_role="TP",
            side="sell",
            direction="long",
            qty="0.1",
            fill_price="51000",
            slippage_bps=2.0,
            realized_pnl_gross="100",
            realized_pnl_net="98",
        )
        store.record_exchange_order_pnl(
            account_id="acc_e2e",
            dry_run=False,
            exchange="binance",
            symbol="BTC/USDT:USDT",
            exchange_order_id="ord-out-1",
            strategy_id="rbot_btc",
            cached_filled_qty="0.1",
            reported_realized_pnl="100",
            reported_fee_quote="2",
            local_net_pnl="98",
            source="my_trades",
            fetched_ts_ms=exit_ts,
        )

    report = generate_review_report(
        ReviewConfig(
            window="7d",
            account_scope="acc_e2e",
            dry_run=False,
            state_db=tmp_path / "no_state.sqlite",
            telemetry_db=tdb,
            audit_db=tmp_path / "no_audit.db",
            now_ms=now_ms,
        ),
        record_run=False,
    )
    bundle = build_evidence_bundle(report, telemetry_db=tdb)
    assert bundle["holding_cohorts"]["4h_24h"]["count"] == 1
    assert bundle["holding_cohorts"]["4h_24h"]["wins"] == 1
    assert any(item["evidence_id"].startswith("pnl:") for item in bundle["exchange_pnl_items"])

    fake_client = MagicMock(spec=LLMClient)
    fake_client.complete_json.return_value = (
        {
            "answer": "近 7 日执行正常，4h_24h 持仓盈利 1 笔。",
            "evidence_refs": ["facts"],
            "proposals": [
                {
                    "title": "核查滑点日志",
                    "kind": "rule",
                    "purpose": "execution_repair",
                    "location": "runner._record_telemetry_fill",
                    "change": "补充记录挂单簿深度快照用于归因分析",
                    "reason": "便于区分盘口深度与滑点来源",
                    "risk": "仅增加只读遥测字段，无热路径风险",
                    "validation": "对比 7 天滑点归因覆盖率",
                    "rollback": "移除字段即可",
                    "evidence_refs": ["facts"],
                }
            ],
        },
        "gpt-mock",
        None,
    )
    res = run_ai_review(report, telemetry_db=tdb, llm_client=fake_client)
    assert res.status == "ok"
    assert len(res.proposals) == 1
    assert res.proposals[0]["executable"] is False
    assert "[DRAFT/只读]" in res.markdown
    assert "[DRAFT/只读]" in res.telegram_summary
    assert len(res.telegram_summary) <= 600
