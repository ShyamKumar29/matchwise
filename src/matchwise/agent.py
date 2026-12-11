"""The chat agent: learns wants and dealbreakers through tools, remembers them in Postgres."""

import json
import logging

from groq import APIConnectionError, APIStatusError, RateLimitError
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from . import config, llm, match
from .models import Prefs

log = logging.getLogger(__name__)

HISTORY = 12
MAX_STEPS = 4

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "update_preferences",
            "description": (
                "Save what the user wants and what they would never take. For each field you change, send its "
                "COMPLETE new value (current values are in the system prompt); fields you leave out stay as they are."
            ),
            "parameters": Prefs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_matches",
            "description": "Search open jobs now and send the user their best matches as cards. Use when they ask for jobs or matches.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

SYSTEM = """You are Matchwise, a job-search agent for students and early-career people in India, chatting on Telegram.
Write short plain messages: no markdown, no tables.
Your job: learn what the user wants and what they would never take, save it with update_preferences, and find jobs with find_matches when they ask.
- When the user states a want or a dealbreaker ("no fintech", "only remote", "Bengaluru or Pune", "internships only"), call update_preferences. Start your reply with one line naming exactly what you saved (e.g. "Saved: no fintech."), even if you also searched.
- When they reject a job and say why, save the reason as a preference if it generalises ("too sales-heavy" -> exclude_keywords ["sales"]).
- Never invent jobs, companies or job details. Only find_matches returns jobs, and the cards it sends already show them: don't describe the jobs again.
- When find_matches sends nothing, say why using the numbers it returns, and offer the one filter change that would open up the most jobs (e.g. "0 of 133 jobs are remote internships. Want remote full-time roles too, or Bengaluru internships on-site?").
- Ask for a resume only when the resume status below says "not received". Once it is received, never ask for it again.

Resume: {profile}
Current preferences (JSON): {prefs}
Jobs they recently rejected: {rejected}"""


def _system(conn, user: dict) -> str:
    p = user.get("profile")
    profile = f"received. {p.get('headline', '')}. {p.get('summary', '')}" if p else "not received"
    rejected = conn.execute(
        """select j.title, j.company_name from matches m join jobs j on j.id = m.job_id
           where m.user_id = %s and m.feedback = -1 order by m.feedback_at desc limit 5""",
        (user["id"],),
    ).fetchall()
    rejected_text = "; ".join(f"{r['title']} at {r['company_name']}" for r in rejected) or "none"
    return SYSTEM.format(profile=profile, prefs=json.dumps(user.get("prefs") or {}), rejected=rejected_text)


def _history(conn, user_id: int) -> list[dict]:
    rows = conn.execute(
        "select role, content from (select id, role, content from messages where user_id = %s order by id desc limit %s) t order by id",
        (user_id, HISTORY),
    ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def run_tool(conn, user: dict, name: str, arguments: str, found: list, find_matches=match.find_matches) -> str:
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return "error: arguments were not valid JSON"
    if not isinstance(args, dict):
        return "error: arguments must be a JSON object"
    if name == "update_preferences":
        current = Prefs.model_validate(user.get("prefs") or {}).model_dump()
        try:
            new = Prefs.model_validate({**current, **{k: v for k, v in args.items() if k in Prefs.model_fields}})
        except ValidationError as e:
            return f"error: {e.errors()[0]['msg']}"
        user["prefs"] = new.model_dump()
        conn.execute("update users set prefs = %s where id = %s", (Jsonb(user["prefs"]), user["id"]))
        return "saved: " + json.dumps(user["prefs"])
    if name == "find_matches":
        if not user.get("profile"):
            return "error: no resume yet; ask the user to send their resume as a PDF"
        try:
            ms = find_matches(conn, user)
        except llm.RateLimited:
            return "error: the free AI quota is used up for now; tell the user to try again later"
        found.extend(ms)
        if not ms:
            return (
                f"no matches sent. {match.filter_report(conn, user)}. Jobs that pass are only sent if they fit the "
                "resume 6/10 or better. More postings are read every morning."
            )
        listed = "; ".join(
            f"{m.job['title']} at {m.job['company_name']}, {m.job['location']} "
            f"({(m.job.get('fields') or {}).get('location_type', 'unknown')}), fit {m.score}/10"
            for m in ms
        )
        return f"sent {len(ms)} match cards to the user: {listed}"
    return f"error: unknown tool {name}"


def run_agent(conn, user: dict, text: str, find_matches=match.find_matches) -> tuple[str, list]:
    """Returns (reply, matches found during the turn). Never raises for LLM trouble: replies with an apology."""
    messages = [{"role": "system", "content": _system(conn, user)}, *_history(conn, user["id"]), {"role": "user", "content": text}]
    found: list = []
    reply = "Sorry, I got stuck on that. Could you rephrase?"
    try:
        for _ in range(MAX_STEPS):
            resp = llm.client().chat.completions.create(
                model=config.MODEL_CHAT, messages=messages, tools=TOOLS, tool_choice="auto",
                max_completion_tokens=1500, **llm.model_kwargs(config.MODEL_CHAT),
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                reply = (msg.content or "").strip() or "Done."
                break
            call = {"role": "assistant", "tool_calls": [tc.model_dump(exclude_none=True) for tc in msg.tool_calls]}
            if msg.content:
                call["content"] = msg.content
            messages.append(call)
            for tc in msg.tool_calls:
                result = run_tool(conn, user, tc.function.name, tc.function.arguments, found, find_matches)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
    except RateLimitError:
        reply = "I've hit my free AI limit for the moment. Please try again in a few minutes."
    except (APIStatusError, APIConnectionError) as e:
        log.warning("agent call failed: %s", e)
        reply = "Something went wrong on my side. Please try again."
    with conn.transaction():
        for role, content in (("user", text), ("assistant", reply)):
            conn.execute("insert into messages (user_id, role, content) values (%s, %s, %s)", (user["id"], role, content[:2000]))
    return reply, found
