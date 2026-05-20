"""Gmail OAuth + read/draft API.

This module is the one place that talks to Gmail. It exposes:
- fetch_unread_threads(since) → list[EmailThread]
- create_draft(thread, body) → draft_id  (writes to Gmail Drafts; NEVER sends)

Safety guard: any call path that attempts a real send raises immediately.
The module has no `send` function. There is no flag to flip. This is by
design — the v1 acceptance criteria require draft-only behavior, enforced
at the code level.
"""

from __future__ import annotations

import base64
import logging
import os
import re
from datetime import datetime, timezone
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from .schemas import EmailMessage, EmailThread

logger = logging.getLogger(__name__)

# Read + draft, no send. If you ever need to add gmail.send, don't.
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
]


class SendForbiddenError(RuntimeError):
    """Raised if anything in this codebase tries to send mail.

    Inbox triage is draft-only by contract. See README and acceptance criteria.
    """


def forbid_send(**kwargs: Any) -> None:
    """Used as a guard inside any helper that might be tempted to send."""
    if kwargs.get("send"):
        raise SendForbiddenError(
            "send=True is not permitted. Inbox triage writes to Gmail Drafts only."
        )
    mode = os.environ.get("INBOX_TRIAGE_MODE", "drafts")
    if mode != "drafts":
        raise SendForbiddenError(
            f"INBOX_TRIAGE_MODE must be 'drafts', got {mode!r}."
        )


def _credentials_paths() -> tuple[Path, Path]:
    creds = Path(os.environ.get("GMAIL_CREDENTIALS_PATH", "./credentials.json"))
    token = Path(os.environ.get("GMAIL_TOKEN_PATH", "./token.json"))
    return creds, token


def get_credentials() -> Credentials:
    """Standard installed-app OAuth flow. Caches the refresh token to token.json."""
    creds_path, token_path = _credentials_paths()
    creds: Credentials | None = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not creds_path.exists():
                raise FileNotFoundError(
                    f"OAuth client secret not found at {creds_path}. "
                    "Download Desktop app credentials from Google Cloud Console "
                    "and set GMAIL_CREDENTIALS_PATH."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(creds_path), SCOPES)
            creds = flow.run_local_server(port=0)
        token_path.write_text(creds.to_json())
    return creds


def _service() -> Any:
    return build("gmail", "v1", credentials=get_credentials(), cache_discovery=False)


# ---------------- read path ----------------


def _decode_part(data: str) -> str:
    return base64.urlsafe_b64decode(data.encode("utf-8")).decode("utf-8", errors="replace")


def _extract_body(payload: dict) -> str:
    """Walk MIME parts; prefer text/plain, fall back to text/html with tags stripped."""
    if not payload:
        return ""
    mime = payload.get("mimeType", "")
    body = payload.get("body", {}) or {}
    data = body.get("data")
    if mime == "text/plain" and data:
        return _decode_part(data)
    parts = payload.get("parts") or []
    plain = [p for p in parts if p.get("mimeType") == "text/plain"]
    for p in plain:
        d = (p.get("body") or {}).get("data")
        if d:
            return _decode_part(d)
    # Recurse into multipart/* containers
    for p in parts:
        if p.get("mimeType", "").startswith("multipart/"):
            inner = _extract_body(p)
            if inner:
                return inner
    # Last resort: any text/html, tags stripped
    html = [p for p in parts if p.get("mimeType") == "text/html"]
    for p in html:
        d = (p.get("body") or {}).get("data")
        if d:
            raw = _decode_part(d)
            return re.sub(r"<[^>]+>", " ", raw)
    if mime == "text/html" and data:
        return re.sub(r"<[^>]+>", " ", _decode_part(data))
    return ""


def _header(headers: list[dict], name: str) -> str:
    name_l = name.lower()
    for h in headers:
        if h.get("name", "").lower() == name_l:
            return h.get("value", "")
    return ""


def _parse_date(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        from email.utils import parsedate_to_datetime

        return parsedate_to_datetime(raw)
    except Exception:
        return None


def _normalize_message(msg: dict) -> EmailMessage:
    headers = (msg.get("payload") or {}).get("headers", []) or []
    to_raw = _header(headers, "To")
    to_list = [t.strip() for t in to_raw.split(",") if t.strip()] if to_raw else []
    return EmailMessage(
        message_id=msg["id"],
        from_addr=_header(headers, "From"),
        to=to_list,
        date=_parse_date(_header(headers, "Date")),
        subject=_header(headers, "Subject"),
        body=_extract_body(msg.get("payload") or {}),
    )


def _gmail_query(since: datetime | None) -> str:
    parts = ["is:unread", "-in:chats", "-in:trash"]
    if since is not None:
        # Gmail's `after:` takes epoch seconds.
        epoch = int(since.replace(tzinfo=since.tzinfo or timezone.utc).timestamp())
        parts.append(f"after:{epoch}")
    return " ".join(parts)


def fetch_unread_threads(
    since: datetime | None = None, *, max_threads: int = 200
) -> list[EmailThread]:
    """Returns unread threads, newest first, normalized to EmailThread shape."""
    svc = _service()
    query = _gmail_query(since)
    logger.debug("Gmail query: %s", query)

    thread_ids: list[str] = []
    page_token: str | None = None
    while len(thread_ids) < max_threads:
        resp = (
            svc.users()
            .threads()
            .list(userId="me", q=query, maxResults=min(100, max_threads), pageToken=page_token)
            .execute()
        )
        for t in resp.get("threads", []) or []:
            thread_ids.append(t["id"])
        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    threads: list[EmailThread] = []
    for tid in thread_ids[:max_threads]:
        full = svc.users().threads().get(userId="me", id=tid, format="full").execute()
        messages = [_normalize_message(m) for m in full.get("messages", []) or []]
        if not messages:
            continue
        subject = next((m.subject for m in messages if m.subject), "(no subject)")
        threads.append(EmailThread(thread_id=tid, subject=subject, messages=messages))
    return threads


# ---------------- write path (drafts only) ----------------


def create_draft(thread: EmailThread, body: str, **kwargs: Any) -> str:
    """Write a reply draft into Gmail Drafts.

    No send. No flag. If a caller passes send=anything-truthy we raise.
    """
    forbid_send(**kwargs)

    latest = thread.latest
    to_addr = latest.from_addr
    subject = thread.subject
    if not subject.lower().startswith("re:"):
        subject = f"Re: {subject}"

    mime = MIMEText(body, "plain", "utf-8")
    mime["To"] = to_addr
    mime["Subject"] = subject

    # Gmail draft creation: encode as raw, attach to existing thread.
    raw = base64.urlsafe_b64encode(mime.as_bytes()).decode("utf-8")
    draft_body = {
        "message": {
            "raw": raw,
            "threadId": thread.thread_id,
        }
    }
    svc = _service()
    resp = svc.users().drafts().create(userId="me", body=draft_body).execute()
    return resp["id"]
