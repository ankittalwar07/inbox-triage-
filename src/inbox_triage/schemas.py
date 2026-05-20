"""Pydantic v2 schemas — the contract between LLM calls and storage."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Classification = Literal[
    "urgent_reply",
    "needs_reply",
    "fyi",
    "newsletter",
    "promotional",
    "automated",
]

REPLY_CLASSIFICATIONS: frozenset[Classification] = frozenset({"urgent_reply", "needs_reply"})


class ClassificationResult(BaseModel):
    """Output of Stage 1. No draft yet — that comes in Stage 2."""

    classification: Classification
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=1, max_length=600)
    suggested_action: str = Field(min_length=1, max_length=300)


class DraftResult(BaseModel):
    """Output of Stage 2. Plain-text reply body — no subject line."""

    draft_reply: str = Field(min_length=1)


class Triage(BaseModel):
    """Full per-thread record persisted to triage.db."""

    thread_id: str
    subject: str
    sender: str
    classification: Classification
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    suggested_action: str
    draft_reply: str | None = None
    last_message_id: str | None = None
    triaged_at: datetime = Field(default_factory=datetime.utcnow)


class EmailMessage(BaseModel):
    """A single message inside a thread, as we feed it to the model."""

    message_id: str
    from_addr: str
    to: list[str] = Field(default_factory=list)
    date: datetime | None = None
    subject: str = ""
    body: str = ""


class EmailThread(BaseModel):
    """Normalized thread shape from gmail_client."""

    thread_id: str
    subject: str
    messages: list[EmailMessage]

    @property
    def latest(self) -> EmailMessage:
        return self.messages[-1]

    @property
    def sender(self) -> str:
        return self.latest.from_addr


class LLMCallLog(BaseModel):
    """Per-call telemetry row written to triage.db."""

    tier: Literal["tier-small", "tier-quality"]
    model: str
    stage: Literal["classification", "drafting", "digest", "voice_distill"]
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cost_usd: float
    latency_ms: int
    success: bool
    error: str | None = None
