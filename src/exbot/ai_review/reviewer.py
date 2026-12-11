# -*- coding: utf-8 -*-
"""Post-market read-only AI review orchestrator and renderers (Module 6 §3.6.2)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ..review import ReviewReport
from .evidence import build_evidence_bundle
from .guardrails import SYSTEM_PROMPT, evidence_refs, normalize_proposals
from .llm_client import AIReviewResult, LLMClient, LLMConfig

__all__ = [
    "render_ai_review_markdown",
    "render_ai_review_telegram",
    "run_ai_review",
]

logger = logging.getLogger(__name__)


def render_ai_review_markdown(result: AIReviewResult) -> str:
    """Render an appendable Markdown section for ``exbot review --ai``."""
    lines: List[str] = [
        "",
        "## 4. 盘后 AI 复盘分析（只读草案 / 非可执行）",
        "",
    ]
    if result.status != "ok":
        lines.append(
            f"- **AI 复盘状态**：`unavailable`（已优雅降级，不影响基础复盘报告）"
        )
        if result.error:
            lines.append(f"- **原因**：`{result.error}`")
        lines.append("")
        return "\n".join(lines)

    meta_parts = [f"**状态**：`ok`", f"**模型**：`{result.model or 'unknown'}`"]
    if result.config_sha256:
        meta_parts.append(f"**配置指纹**：`{result.config_sha256[:12]}`")
    lines.append("- " + " | ".join(meta_parts))
    lines.append("")
    if result.answer:
        lines.append(result.answer.strip())
        lines.append("")

    if result.proposals:
        lines.append("### 4.1 待人工审核草案建议 (`executable=false`)")
        lines.append("")
        for idx, prop in enumerate(result.proposals, 1):
            title = prop.get("title", "未命名建议")
            purpose = prop.get("purpose", "unknown")
            kind = prop.get("kind", "rule")
            lines.append(f"{idx}. **[DRAFT/只读]** `{title}`（类型=`{kind}`，目的=`{purpose}`）")
            if kind == "parameter":
                lines.append(
                    f"   - 参数：`{prop.get('parameter')}` "
                    f"（当前 `{prop.get('current_value')}` -> 候选 `{prop.get('proposed_value')}`）"
                )
                lines.append(f"   - 数值依据：{prop.get('value_basis')}")
            else:
                lines.append(f"   - 位置：`{prop.get('location')}`")
                lines.append(f"   - 变更：{prop.get('change')}")
            lines.append(f"   - 理由：{prop.get('reason')}")
            lines.append(f"   - 风险与护栏：{prop.get('risk')}")
            lines.append(f"   - 验证标准：{prop.get('validation')}")
            lines.append(f"   - 回滚条件：{prop.get('rollback')}")
            lines.append(f"   - 证据引用：`{', '.join(prop.get('evidence_refs') or [])}`")
        lines.append("")
    else:
        lines.append("- 当前窗口无通过护栏校验的参数/规则草案建议。")
        lines.append("")

    return "\n".join(lines)


def render_ai_review_telegram(result: AIReviewResult, *, max_chars: int = 600) -> str:
    """Render a compact Telegram summary (strictly <= 600 chars) with ``[DRAFT/只读]`` tags."""
    limit = max(100, int(max_chars))
    if result.status != "ok":
        msg = f"🤖 AI 盘后复盘: unavailable ({result.error or 'llm_unavailable'})"
        return msg[:limit]

    lines: List[str] = ["🤖 AI 盘后复盘（只读）"]
    if result.answer:
        first_line = " ".join(result.answer.strip().splitlines())
        lines.append(first_line[:220])
    for prop in result.proposals:
        title = str(prop.get("title") or "").strip()
        if prop.get("kind") == "parameter":
            detail = f"{prop.get('parameter')}={prop.get('proposed_value')}"
            lines.append(f"• [DRAFT/只读] {title} ({detail})")
        else:
            lines.append(f"• [DRAFT/只读] {title}")

    text = "\n".join(lines)
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def run_ai_review(
    report: ReviewReport,
    *,
    config_path: Optional[Union[str, Path]] = None,
    state_db: Optional[Union[str, Path]] = None,
    telemetry_db: Optional[Union[str, Path]] = None,
    audit_db: Optional[Union[str, Path]] = None,
    llm_client: Optional[LLMClient] = None,
    llm_config: Optional[LLMConfig] = None,
) -> AIReviewResult:
    """Run the full offline read-only AI review pipeline with graceful degradation."""
    try:
        evidence = build_evidence_bundle(
            report,
            state_db=state_db,
            telemetry_db=telemetry_db,
            audit_db=audit_db,
            config_path=config_path,
        )
        allowed_refs = evidence_refs(evidence)
        cfg_snap = evidence.get("config_snapshot") or {}
        allowed_config_keys = cfg_snap.get("parameters") or {}
        cfg_sha = cfg_snap.get("config_sha256")

        payload = {
            "evidence": evidence,
            "allowed_evidence_ids": sorted(allowed_refs),
        }

        client = llm_client or LLMClient(llm_config)
        parsed, model, err = client.complete_json(
            system_prompt=SYSTEM_PROMPT,
            user_payload=payload,
        )
        if err is not None or parsed is None:
            res = AIReviewResult(
                status="unavailable",
                model=model,
                error=err or "empty_response",
                config_sha256=cfg_sha,
            )
            res.markdown = render_ai_review_markdown(res)
            res.telegram_summary = render_ai_review_telegram(res)
            return res

        answer = str(parsed.get("answer") or "").strip()[:30000]
        if not answer:
            res = AIReviewResult(
                status="unavailable",
                model=model,
                error="empty_answer",
                config_sha256=cfg_sha,
            )
            res.markdown = render_ai_review_markdown(res)
            res.telegram_summary = render_ai_review_telegram(res)
            return res

        raw_refs = parsed.get("evidence_refs")
        clean_refs = (
            list(dict.fromkeys(r.strip() for r in raw_refs if isinstance(r, str) and r.strip() in allowed_refs))[:20]
            if isinstance(raw_refs, list)
            else []
        )
        proposals = normalize_proposals(
            parsed.get("proposals"),
            allowed_refs,
            allowed_config_keys,
            config_sha256=cfg_sha,
        )

        res = AIReviewResult(
            status="ok",
            answer=answer,
            proposals=proposals,
            evidence_refs=clean_refs,
            model=model,
            error=None,
            config_sha256=cfg_sha,
        )
        res.markdown = render_ai_review_markdown(res)
        res.telegram_summary = render_ai_review_telegram(res)
        return res
    except Exception as exc:  # noqa: BLE001
        logger.warning("AI review failed (gracefully degraded): %s", exc)
        res = AIReviewResult(
            status="unavailable",
            error=f"internal_error:{exc}",
        )
        res.markdown = render_ai_review_markdown(res)
        res.telegram_summary = render_ai_review_telegram(res)
        return res
