"""Blocking business logic used by the bot and the digest (both run it in a worker thread)."""

import io
import json
import logging
import re

from psycopg.types.json import Jsonb
from pypdf import PdfReader

from . import agent, db, llm, match

log = logging.getLogger(__name__)


class ResumeError(Exception):
    """A message we can show the user as-is."""


def get_or_create_user(conn, telegram_id: int, name: str | None = None) -> dict:
    return conn.execute(
        """insert into users (telegram_id, name) values (%s, %s)
           on conflict (telegram_id) do update set name = coalesce(excluded.name, users.name), active = true
           returning *""",
        (telegram_id, name),
    ).fetchone()


def pdf_text(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((page.extract_text() or "") for page in reader.pages[:6])
    except Exception as e:  # pypdf raises many types for broken or encrypted files
        raise ResumeError("I couldn't open that PDF. Is it password-protected or damaged?") from e
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) < 200:
        raise ResumeError(
            "I couldn't read text from that PDF; it may be a scanned image. "
            "Please send a PDF exported from Word, Google Docs or LaTeX."
        )
    return text


def save_resume(telegram_id: int, name: str | None, data: bytes) -> dict:
    """Raises ResumeError (show to user) or llm.RateLimited / llm.LLMError."""
    text = pdf_text(data)
    profile = llm.parse_resume(text).model_dump()
    with db.connect() as conn:
        user = get_or_create_user(conn, telegram_id, name)
        conn.execute("update users set resume_text = %s, profile = %s where id = %s", (text, Jsonb(profile), user["id"]))
        # Put the upload in the chat history, or the agent sees its own earlier "send your resume" and repeats it.
        conn.execute(
            "insert into messages (user_id, role, content) values (%s, 'assistant', %s)",
            (user["id"], f"Resume received and read: {profile.get('headline', '')}"[:2000]),
        )
    return profile


def chat(telegram_id: int, name: str | None, text: str) -> tuple[str, list[tuple[int, match.Match]]]:
    with db.connect() as conn:
        user = get_or_create_user(conn, telegram_id, name)
        reply, found = agent.run_agent(conn, user, text)
        return reply, match.save_matches(conn, user["id"], found)


def find_and_save(telegram_id: int, relaxed: bool = False) -> list[tuple[int, match.Match]]:
    """Raises llm.RateLimited."""
    with db.connect() as conn:
        user = conn.execute("select * from users where telegram_id = %s", (telegram_id,)).fetchone()
        if not user:
            return []
        return match.save_matches(conn, user["id"], match.find_matches(conn, user, relaxed))


def filter_report(telegram_id: int) -> str:
    with db.connect() as conn:
        user = conn.execute("select * from users where telegram_id = %s", (telegram_id,)).fetchone()
        return match.filter_report(conn, user) if user else ""


def forget_matches(match_ids: list[int]) -> None:
    """Drop matches that never reached the user, so a later run can send them again."""
    if match_ids:
        with db.connect() as conn:
            conn.execute("delete from matches where id = any(%s) and feedback is null", (match_ids,))


def has_resume(telegram_id: int) -> bool:
    with db.connect() as conn:
        row = conn.execute("select profile is not null as ok from users where telegram_id = %s", (telegram_id,)).fetchone()
        return bool(row and row["ok"])


def set_feedback(telegram_id: int, match_id: int, value: int) -> bool:
    """Only the user who received a match can rate it (callback data comes from the client)."""
    with db.connect() as conn:
        cur = conn.execute(
            """update matches m set feedback = %s, feedback_at = now() from users u
               where m.id = %s and m.user_id = u.id and u.telegram_id = %s""",
            (value, match_id, telegram_id),
        )
        return cur.rowcount == 1


def prefs_text(telegram_id: int) -> str:
    with db.connect() as conn:
        user = conn.execute("select profile, prefs from users where telegram_id = %s", (telegram_id,)).fetchone()
    if not user:
        return "I don't know you yet. Send /start."
    prefs = {k: v for k, v in (user["prefs"] or {}).items() if v not in ([], "", False, None)}
    profile = user["profile"] or {}
    head = f"Resume: {profile.get('headline', '')}" if profile else "Resume: not sent yet"
    body = json.dumps(prefs, indent=2, ensure_ascii=False) if prefs else "No preferences yet. Tell me what you want and what you'd never take."
    return f"{head}\n\nPreferences:\n{body}"


def delete_user(telegram_id: int) -> bool:
    with db.connect() as conn:
        return conn.execute("delete from users where telegram_id = %s", (telegram_id,)).rowcount == 1


def active_users() -> list[int]:
    with db.connect() as conn:
        rows = conn.execute("select telegram_id from users where active and profile is not null order by id").fetchall()
        return [r["telegram_id"] for r in rows]


def deactivate(telegram_id: int) -> None:
    with db.connect() as conn:
        conn.execute("update users set active = false where telegram_id = %s", (telegram_id,))
