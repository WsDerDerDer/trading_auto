# -*- coding: utf-8 -*-
"""Offline read-only post-market AI strategy review package (Module 6 §3.6)."""

from __future__ import annotations

from .evidence import (
    HOLDING_BUCKETS,
    build_evidence_bundle,
    classify_holding_bucket,
    load_redacted_config_snapshot,
)
from .guardrails import (
    SYSTEM_PROMPT,
    evidence_refs,
    normalize_proposals,
)
from .llm_client import (
    AIReviewResult,
    LLMClient,
    LLMConfig,
)
from .reviewer import (
    render_ai_review_markdown,
    render_ai_review_telegram,
    run_ai_review,
)

__all__ = [
    "AIReviewResult",
    "HOLDING_BUCKETS",
    "LLMClient",
    "LLMConfig",
    "SYSTEM_PROMPT",
    "build_evidence_bundle",
    "classify_holding_bucket",
    "evidence_refs",
    "load_redacted_config_snapshot",
    "normalize_proposals",
    "render_ai_review_markdown",
    "render_ai_review_telegram",
    "run_ai_review",
]
