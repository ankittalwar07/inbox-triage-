# inbox-triage

Triage Gmail every morning. Classify unread threads, draft voice-matched replies
for the ones that need them, deliver a daily digest of "what actually needs me."

**Drafts only.** Drafts go to Gmail Drafts. Nothing is ever sent automatically.
The send path is guarded at the code level — there is no flag to flip.

---

## Status

This branch covers **steps 1–5** of the build order. Stages 2 (drafting) and 3
(digest) are scaffolded but disabled pending review of Stage 1 (classification)
on real mail.

What runs today:

- Gmail OAuth + read/draft client (`gmail_client.py`)
- LiteLLM tier router with fallbacks, prompt-cache support, per-call cost
  logging (`llm.py` + `config/models.yaml`)
- SQLite state (`storage.py`)
- Single-message classification, structured output via Instructor (`agent.py`)
- `uv run triage classify-sample --n 10` — the step-5 verification command

What's stubbed: voice distill, drafting, digest, eval harness, cron — see the
build order at the bottom of this file.

---

## Setup

### 1. Install

```bash
uv sync
```

Python 3.11+ required.

### 2. Gmail OAuth (one time)

1. In [Google Cloud Console](https://console.cloud.google.com/), create a project
   and enable the **Gmail API**.
2. Configure the OAuth consent screen (External, Testing is fine; add yourself as
   a test user).
3. Create **OAuth client ID → Desktop app** credentials and download the JSON.
4. Save it as `credentials.json` in the repo root (or point
   `GMAIL_CREDENTIALS_PATH` at it).

The first command that touches Gmail will open a browser, ask you to authorize,
and write `token.json` next to `credentials.json`. Both files are gitignored.

Scopes requested:

- `gmail.readonly` — fetch unread threads
- `gmail.compose` — create drafts

There is no `gmail.send` scope. By design.

Alternative: Google Workspace MCP exposes the same Gmail surface and can be
wired in instead of the direct OAuth client. The codebase isolates Gmail
access behind `gmail_client.py` so swapping is local.

### 3. LLM credentials

Copy `.env.example` to `.env` and fill in whichever provider you'll route to.

- **tier-small** (classification, digest) defaults to a free provider — Groq's
  `llama-3.3-70b-versatile`. Setting `GROQ_API_KEY` is enough to get going.
- **tier-quality** (drafting) is configured to use Anthropic by default so
  prompt caching engages on the drafting system prompt. Set `ANTHROPIC_API_KEY`
  before you run Stage 2.

Tiers and their fallback chains live in `config/models.yaml`. Edit that file to
swap providers — `llm.py` reads it on import.

### 4. Verify Stage 1 on real mail

```bash
uv run triage classify-sample --n 10
```

Prints a rich table of the 10 most recent unread threads with their predicted
label, confidence, reasoning, and suggested action. Token usage and cost for
each call land in `data/triage.db` (`llm_calls` table).

Inspect the DB:

```bash
sqlite3 data/triage.db "SELECT classification, COUNT(*) FROM triage GROUP BY 1;"
sqlite3 data/triage.db "SELECT tier, model, SUM(input_tokens), SUM(output_tokens), SUM(cost_usd) FROM llm_calls GROUP BY 1,2;"
```

---

## Voice handling (later — step 6)

Voice handling is two pieces:

1. **`voice_samples/`** — drop 20–30 of your verbatim sent emails as `.txt`
   files. Gitignored. Never leaves your machine except as input to the distill
   step below.
2. **`uv run distill-voice`** — one-shot. Uses `tier-quality` to read every
   sample and emit `voice_spec.md` (~1500 tokens) describing your openers,
   sign-offs, sentence rhythm, hedging style, formality bands. Also gitignored.

Daily runs load `voice_spec.md` only — never the verbatim samples. The spec is
small and cacheable; the samples would blow the budget. Same Anthropic cache
key is reused across every draft in a daily batch, so cache hit rate after the
first draft is ~90%.

---

## Architecture

Three stages, run serially per daily batch:

```
Stage 1  classify (tier-small)
  └─ for each unread thread → ClassificationResult → triage.db
     - voice samples NOT loaded (saves massive tokens)
     - cached by (thread_id, last_message_id) — unchanged threads skip the LLM

Stage 2  draft (tier-quality)
  └─ for each {urgent_reply, needs_reply} → DraftResult → Gmail Drafts
     - voice_spec.md in system prompt with Anthropic ephemeral cache
     - same cache key across the whole daily batch

Stage 3  digest (tier-small)
  └─ summarize today's triage → email/Slack
```

Three stages — intentionally not a multi-agent loop. Token efficiency comes from:

1. Most threads (newsletter/promotional/automated/fyi) never reach `tier-quality`.
2. The expensive drafting system prompt is cached, paid for once per batch.
3. Bodies are truncated to per-tier budgets (1500 toks for classification,
   4000 for drafting; reply chains keep only the last 3 turns).
4. Classification results are cached by `(thread_id, last_message_id)`.
5. The agent checks the daily $USD cap before every call.

---

## Safety guard

`gmail_client.create_draft()` calls `forbid_send(**kwargs)`. Passing
`send=True` (or anything truthy under the `send` keyword) raises
`SendForbiddenError`. `INBOX_TRIAGE_MODE` must equal `"drafts"`.

There is no `send_email` function in this codebase. Don't add one.

---

## Build order

1. [x] Gmail OAuth + client
2. [x] `config/models.yaml` + `llm.py`
3. [x] SQLite storage schema
4. [x] Pydantic schemas
5. [x] Single-message classification (tier-small) via Instructor
       ⟵ **review checkpoint — currently here**
6. [ ] Voice distill + `voice_spec.md`
7. [ ] Drafting stage with Anthropic prompt cache
8. [ ] Batch loop + rate limiting
9. [ ] Digest generator
10. [ ] Eval harness on 50 labeled emails
11. [ ] `uv run triage --since 24h`
12. [ ] APScheduler cron config
13. [ ] Full setup walkthrough (this README) — partial
14. [ ] CI workflow
