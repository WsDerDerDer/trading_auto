# -*- coding: utf-8 -*-
"""Offline OpenAI-compatible LLM client for read-only post-market AI review (Module 6 §3.6.2).

Uses the existing direct dependency ``requests>=2.31`` (zero new dependencies).
Gracefully degrades to ``AIReviewResult(status="unavailable", error=...)`` on
missing environment variables, timeout, non-2xx HTTP status, or non-JSON output
so ``exbot review --ai`` is never interrupted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
import re
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple

import requests

__all__ = [
    "AIReviewResult",
    "LLMClient",
    "LLMConfig",
]

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


@dataclass
class LLMConfig:
    """Configuration for OpenAI-compatible ``POST {api_base}/chat/completions``."""

    api_base: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    timeout_sec: float = 30.0
    max_retries: int = 1
    temperature: float = 0.2

    def resolve(self) -> Tuple[str, str, str]:
        base = (self.api_base if self.api_base is not None else os.environ.get("EXBOT_AI_API_BASE", "")).strip()
        key = (self.api_key if self.api_key is not None else os.environ.get("EXBOT_AI_API_KEY", "")).strip()
        model = (self.model if self.model is not None else os.environ.get("EXBOT_AI_MODEL", "")).strip()
        return base, key, model


@dataclass
class AIReviewResult:
    """Structured result of offline post-market AI review (strictly read-only)."""

    status: Literal["ok", "unavailable"]
    answer: str = ""
    proposals: List[Dict[str, Any]] = field(default_factory=list)
    evidence_refs: List[str] = field(default_factory=list)
    model: str = ""
    error: Optional[str] = None
    markdown: str = ""
    telegram_summary: str = ""
    config_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "answer": self.answer,
            "proposals": list(self.proposals),
            "evidence_refs": list(self.evidence_refs),
            "model": self.model,
            "error": self.error,
            "config_sha256": self.config_sha256,
            "telegram_summary": self.telegram_summary,
        }


def _extract_json_object(raw_content: str) -> Optional[Dict[str, Any]]:
    text = str(raw_content or "").strip()
    if not text:
        return None
    m = _JSON_FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


class LLMClient:
    """Synchronous OpenAI-compatible HTTP client using ``requests>=2.31``."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig()

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        model_override: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], str, Optional[str]]:
        """Call ``POST {api_base}/chat/completions`` and return ``(parsed_dict, model, error)``.

        Never raises; any configuration, network, HTTP, or JSON error is
        returned in the ``error`` string for graceful degradation.
        """
        api_base, api_key, env_model = self.config.resolve()
        model = (model_override or env_model or "").strip()

        missing: List[str] = []
        if not api_base:
            missing.append("EXBOT_AI_API_BASE")
        if not api_key:
            missing.append("EXBOT_AI_API_KEY")
        if not model:
            missing.append("EXBOT_AI_MODEL")
        if missing:
            return None, model, f"missing_env:{','.join(missing)}"

        url = f"{api_base.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        try:
            user_text = json.dumps(user_payload, ensure_ascii=False, default=str)
        except Exception as exc:  # noqa: BLE001
            return None, model, f"payload_serialize_error:{exc}"

        body = {
            "model": model,
            "temperature": float(self.config.temperature),
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": str(system_prompt)},
                {"role": "user", "content": user_text},
            ],
        }

        max_attempts = 1 + max(0, min(1, int(self.config.max_retries)))
        timeout = max(1.0, float(self.config.timeout_sec))
        last_error: Optional[str] = None

        for attempt in range(max_attempts):
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=timeout,
                )
            except requests.Timeout as exc:
                last_error = f"timeout:{exc}"
                if attempt + 1 < max_attempts:
                    continue
                return None, model, last_error
            except requests.RequestException as exc:
                last_error = f"request_error:{exc}"
                if attempt + 1 < max_attempts:
                    continue
                return None, model, last_error
            except Exception as exc:  # noqa: BLE001
                return None, model, f"unexpected_request_error:{exc}"

            status_code = int(getattr(resp, "status_code", 0) or 0)
            if status_code < 200 or status_code >= 300:
                snippet = str(getattr(resp, "text", "") or "")[:200]
                last_error = f"http_{status_code}:{snippet}"
                if status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_attempts:
                    continue
                return None, model, last_error

            try:
                outer = resp.json()
            except Exception as exc:  # noqa: BLE001
                return None, model, f"invalid_outer_json:{exc}"

            if not isinstance(outer, dict):
                return None, model, "invalid_outer_json:not_dict"

            choices = outer.get("choices")
            if not isinstance(choices, list) or not choices:
                return None, model, "invalid_response:missing_choices"
            first_choice = choices[0]
            msg = first_choice.get("message") if isinstance(first_choice, dict) else None
            content = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(content, str) or not content.strip():
                return None, model, "invalid_response:empty_content"

            parsed = _extract_json_object(content)
            if parsed is None:
                return None, model, "invalid_content_json"

            return parsed, model, None

        return None, model, last_error or "unknown_llm_error"
