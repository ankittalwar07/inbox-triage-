"""Three-stage pipeline. Steps 1-5 implement Stage 1 only; later steps add 2 and 3."""

from __future__ import annotations

import logging
from datetime import datetime

from .llm import complete_structured, load_config, truncate_to_tokens
from .prompts import CLASSIFICATION_SYSTEM, classification_user_prompt
from .schemas import ClassificationResult, EmailThread, Triage
from .storage import get_cached_classification, upsert_triage

logger = logging.getLogger(__name__)


def _build_classification_messages(thread: EmailThread) -> list[dict]:
    """One model call per thread, fed the most recent message only."""
    cfg = load_config()
    latest = thread.latest
    truncated_body = truncate_to_tokens(latest.body, cfg.classification_body_tokens)
    user = classification_user_prompt(
        subject=thread.subject,
        from_addr=latest.from_addr,
        to=latest.to,
        date=latest.date.isoformat() if latest.date else "",
        body=truncated_body,
    )
    return [
        {"role": "system", "content": CLASSIFICATION_SYSTEM},
        {"role": "user", "content": user},
    ]


def classify_thread(thread: EmailThread) -> ClassificationResult:
    """Stage 1. Tier-small; voice samples NOT loaded.

    Caches on (thread_id, last_message_id): unchanged threads skip the LLM.
    """
    cached = get_cached_classification(thread.thread_id, thread.latest.message_id)
    if cached is not None:
        logger.debug("Cache hit on %s, skipping classification", thread.thread_id)
        return cached

    messages = _build_classification_messages(thread)
    result = complete_structured(
        tier="tier-small",
        stage="classification",
        response_model=ClassificationResult,
        messages=messages,
        max_tokens=400,
        temperature=0.1,
    )

    upsert_triage(
        Triage(
            thread_id=thread.thread_id,
            subject=thread.subject,
            sender=thread.sender,
            classification=result.classification,
            confidence=result.confidence,
            reasoning=result.reasoning,
            suggested_action=result.suggested_action,
            draft_reply=None,
            last_message_id=thread.latest.message_id,
            triaged_at=datetime.utcnow(),
        )
    )
    return result
