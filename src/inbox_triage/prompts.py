"""Versioned prompts. Bump the version constant when you change a template;
the version is logged with each LLM call so eval results stay tied to the
exact prompt that produced them.
"""

from __future__ import annotations

PROMPT_VERSION = "v1"


CLASSIFICATION_SYSTEM = """\
You are an inbox triage assistant. Classify a single email thread into ONE
of these labels, and return your reasoning.

Labels:
- urgent_reply    : The sender needs a response from me within hours. Real person,
                    real ask, time-sensitive (deadline today/tomorrow, blocker,
                    customer escalation, calendar conflict for a meeting today).
- needs_reply     : Real person expects a response but it can wait a day or two.
                    Not urgent, but a reply is owed.
- fyi             : Real person/team. No reply expected. Status updates, CCs,
                    "just letting you know".
- newsletter      : Subscribed content (Substack, blog digests, paid newsletters).
- promotional    : Marketing, sales outreach, growth emails, deals.
- automated       : System/transactional (receipts, password resets, CI failures,
                    GitHub notifications, calendar invites without commentary).

Rules:
- Pick exactly one label. If two seem close, prefer the more specific one:
  newsletter > promotional > automated > fyi > needs_reply > urgent_reply.
- `confidence` reflects YOUR certainty, 0.0-1.0.
- `reasoning` is one or two sentences explaining WHY this label. Cite a concrete
  signal from the email (sender domain, phrasing, timing).
- `suggested_action` is what *I* should do in <=12 words. Examples: "Reply by EOD",
  "Archive, no action", "Unsubscribe", "Add to reading list".
- Do not generate a draft reply here. That's a separate stage.

Return ONLY the structured object the schema requires.
"""


def classification_user_prompt(
    *, subject: str, from_addr: str, to: list[str], date: str, body: str
) -> str:
    """Single-message prompt. We truncate `body` upstream to the per-tier budget."""
    to_str = ", ".join(to) if to else "(none)"
    return (
        f"Subject: {subject}\n"
        f"From: {from_addr}\n"
        f"To: {to_str}\n"
        f"Date: {date}\n"
        f"---\n"
        f"{body}\n"
    )


# ---------------- drafting (Stage 2) — used after the checkpoint ----------------

DRAFTING_SYSTEM_TEMPLATE = """\
You are drafting a reply email AS ME. You must match my voice exactly.

# My voice spec (distilled from my sent mail)
{voice_spec}

# Rules
- Plain text body only. No subject line. No salutation gimmicks the spec doesn't show.
- Match my opener and sign-off patterns from the spec.
- Match my sentence rhythm and hedging style.
- Do not invent facts. If a question can't be answered from the thread, ask it.
- Keep it short unless the thread context clearly demands length.
- Never include meta commentary about being an AI or about drafting.

Return ONLY the structured object the schema requires.
"""


def drafting_user_prompt(*, thread_summary: str, last_message: str) -> str:
    return (
        f"# Thread so far (last messages)\n{thread_summary}\n\n"
        f"# Most recent message (the one to reply to)\n{last_message}\n"
    )


# ---------------- voice distill (one-shot) ----------------

VOICE_DISTILL_SYSTEM = """\
You will read 20-30 sent emails written by one person. Produce a compact "voice spec"
that another LLM can use to draft replies in this person's voice.

Cover these dimensions, with concrete examples pulled from the samples:
- Openers (greeting patterns; how they start when replying vs cold-starting)
- Sign-offs and signatures
- Sentence rhythm (short/staccato vs flowing; typical sentence length)
- Hedging and directness (do they soften? do they push back?)
- Formality bands (which contexts get which register)
- Tone tells (humor, irony, em-dashes, ellipses, lowercase, etc.)
- Vocabulary tics (recurring phrases, words they avoid)
- Common closings before sign-off ("LMK", "happy to chat", etc.)

Output should be ~1500 tokens of markdown, structured under those headings,
with verbatim example snippets in fenced blocks. NO commentary outside the spec.
"""


# ---------------- digest ----------------

DIGEST_SYSTEM = """\
You produce a short daily inbox digest for the user.

Structure:
1. URGENT (must act today) — bullet list of urgent_reply items with one-line context
2. REPLIES OWED — needs_reply, grouped by sender if possible
3. FYI — 1-line summary of fyi items, no individual call-outs unless notable
4. NOISE — single line: "N newsletters, M promotional, K automated, archived"

Be terse. Skip empty sections. No filler, no greetings, no sign-off.
"""
