"""Ranking: dealbreaker filters -> hybrid retrieval (pgvector + full-text, RRF) -> LLM judge -> grounded reasons."""

import html
import logging
import re
from collections import Counter
from dataclasses import dataclass

from psycopg.types.json import Jsonb

from . import config, embed, llm

log = logging.getLogger(__name__)

RRF_K = 60
JOB_COLUMNS = "id, source, company, company_name, ext_id, title, location, remote, url, description, posted_at, fields"
OPEN = "closed_at is null and fields is not null and embedding is not null and coalesce(posted_at, first_seen) > now() - %(age)s * interval '1 day'"


@dataclass
class Match:
    job: dict
    score: int
    reasons: list[dict]  # [{"claim", "resume_evidence"}]
    missing: list[str]
    outside: str | None = None  # which soft filter this job breaks (relaxed search only)


# Filters a user may see broken when they ask for matches and nothing passes them all.
# Company, industry and keyword exclusions are never relaxed.
SOFT_PREFS = ("work_modes", "locations", "internship_only", "no_internships")


def rrf(*rankings: list[int]) -> list[int]:
    """Reciprocal Rank Fusion: rewards items ranked high by any list, no score calibration needed."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (RRF_K + rank + 1)
    return sorted(scores, key=lambda i: -scores[i])


def query_text(profile: dict, prefs: dict) -> str:
    skills = ", ".join(s["name"] for s in profile.get("skills", []))
    roles = ", ".join([*prefs.get("roles_wanted", []), *profile.get("roles_suggested", [])])
    return f"{profile.get('headline', '')}. Looking for: {roles}. Skills: {skills}"


def query_terms(profile: dict, prefs: dict) -> str:
    """Postgres websearch_to_tsquery input: skills and roles OR-ed together."""
    words = []
    for t in [*prefs.get("roles_wanted", []), *profile.get("roles_suggested", []), *(s["name"] for s in profile.get("skills", []))]:
        t = " ".join(re.sub(r"[^\w+#. ]", " ", t).split())  # drops quotes and '-', which websearch syntax treats as operators
        if t:
            words.append(f'"{t}"' if " " in t else t)
    return " or ".join(dict.fromkeys(words))


ALIASES = {"bangalore": "bengaluru", "gurgaon": "gurugram", "bombay": "mumbai", "madras": "chennai", "calcutta": "kolkata"}
EXPAND = {"ncr": ["delhi", "gurugram", "noida"], "delhi ncr": ["delhi", "gurugram", "noida"]}


def _norm_place(s: str) -> str:
    s = s.lower()
    for a, b in ALIASES.items():
        s = re.sub(rf"\b{a}\b", b, s)
    return s


def dealbreaker(job: dict, prefs: dict) -> str | None:
    """Why a job is ruled out, or None. Deterministic, so a dealbreaker can never leak into a digest."""
    f = job.get("fields") or {}
    company = f"{job['company_name']} {job['company']}".lower()
    for c in prefs.get("exclude_companies", []):
        if c.strip() and c.strip().lower() in company:
            return f"company: {c}"
    industry = (f.get("industry") or "").lower()
    for ind in prefs.get("exclude_industries", []):
        i = ind.strip().lower()
        if i and industry and (i in industry or industry in i):
            return f"industry: {ind}"
    title = job["title"].lower()
    for kw in prefs.get("exclude_keywords", []):
        if kw.strip() and re.search(rf"\b{re.escape(kw.strip().lower())}\b", title):
            return f"keyword: {kw}"
    modes = prefs.get("work_modes") or []
    mode = f.get("location_type", "unknown")
    if modes and mode != "unknown" and mode not in modes:
        return f"work mode: {mode}"
    if prefs.get("internship_only") and not f.get("is_internship"):
        return "not an internship"
    if prefs.get("no_internships") and f.get("is_internship"):
        return "internship"
    wanted = []
    for loc in prefs.get("locations", []):
        loc = _norm_place(loc.strip())
        wanted += EXPAND.get(loc, [loc] if loc else [])
    if wanted:
        remote_ok = not modes or "remote" in modes
        is_remote = mode == "remote" or bool(job.get("remote"))
        where = _norm_place(f"{job['location']} {' '.join(f.get('locations', []))}")
        if not (remote_ok and is_remote) and not any(w in where for w in wanted):
            return "location"
    return None


def candidates(conn, user: dict, mode: str = "hybrid", exclude_sent: bool = True, limit: int = 100) -> list[dict]:
    """Ranked open jobs that pass the user's dealbreakers. mode: dense | fts | hybrid."""
    profile, prefs = user.get("profile") or {}, user.get("prefs") or {}
    where = OPEN + (" and id not in (select job_id from matches where user_id = %(uid)s)" if exclude_sent else "")
    params = {"age": config.MAX_JOB_AGE_DAYS, "uid": user["id"], "limit": limit}
    rankings = []
    if mode in ("dense", "hybrid"):
        params["q"] = embed.query(query_text(profile, prefs))
        rows = conn.execute(f"select id from jobs where {where} order by embedding <=> %(q)s limit %(limit)s", params)
        rankings.append([r["id"] for r in rows])
    if mode in ("fts", "hybrid"):
        params["terms"] = query_terms(profile, prefs)
        if params["terms"]:
            rows = conn.execute(
                f"""select id from jobs where {where} and tsv @@ websearch_to_tsquery('english', %(terms)s)
                    order by ts_rank(tsv, websearch_to_tsquery('english', %(terms)s)) desc limit %(limit)s""",
                params,
            )
            rankings.append([r["id"] for r in rows])
    ids = rrf(*rankings)
    if not ids:
        return []
    rows = {r["id"]: r for r in conn.execute(f"select {JOB_COLUMNS} from jobs where id = any(%s)", (ids,))}
    return [rows[i] for i in ids if i in rows and dealbreaker(rows[i], prefs) is None]


def filter_report(conn, user: dict) -> str:
    """Why a search came back empty: how many open jobs pass the user's filters and which filters removed the rest."""
    rows = conn.execute(
        f"""select company, company_name, title, location, remote, fields from jobs
            where {OPEN} and id not in (select job_id from matches where user_id = %(uid)s)""",
        {"age": config.MAX_JOB_AGE_DAYS, "uid": user["id"]},
    ).fetchall()
    why = Counter(dealbreaker(r, user.get("prefs") or {}) or "passes" for r in rows)
    passing = why.pop("passes", 0)
    removed = ", ".join(f"{reason} ({n})" for reason, n in why.most_common(4))
    return f"{len(rows)} open jobs searched, {passing} pass the filters" + (f"; removed by {removed}" if removed else "")


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]+", s.lower())


def grounded(evidence: str, resume_text: str, threshold: float = 0.7) -> bool:
    """Most of the evidence's words must appear in the resume.
    shortcut: bag-of-words overlap, not exact quote matching; upgrade to fuzzy span matching if reasons drift."""
    ev = _tokens(evidence)
    if not ev:
        return False
    words = set(_tokens(resume_text))
    return sum(t in words for t in ev) / len(ev) >= threshold


def find_matches(conn, user: dict, relaxed: bool = False) -> list[Match]:
    """Up to MATCHES_PER_DAY matches, each with grounded reasons. May return [] (a quiet morning). Raises llm.RateLimited.
    relaxed: ignore SOFT_PREFS and label each match with the filter it breaks."""
    if not user.get("profile") or not user.get("resume_text"):
        return []
    strict = user.get("prefs") or {}
    if relaxed:
        user = {**user, "prefs": {k: v for k, v in strict.items() if k not in SOFT_PREFS}}
    picked, per_company = [], {}
    for job in candidates(conn, user):
        if per_company.get(job["company"], 0) >= 2:  # diversity: at most 2 per company
            continue
        per_company[job["company"]] = per_company.get(job["company"], 0) + 1
        picked.append(job)
        if len(picked) == config.CANDIDATES_TO_JUDGE:
            break
    if not picked:
        return []
    try:
        verdicts = llm.judge_matches(user["profile"], user.get("prefs") or {}, user["resume_text"], picked)
    except llm.LLMError as e:
        log.warning("judge failed for user %s: %s", user["id"], e)
        return []
    by_id, seen, out = {j["id"]: j for j in picked}, set(), []
    for v in verdicts.verdicts:
        job = by_id.get(v.job_id)
        if job is None or v.job_id in seen or v.fit_score < config.MIN_FIT:
            continue
        seen.add(v.job_id)
        reasons = [r.model_dump() for r in v.reasons if grounded(r.resume_evidence, user["resume_text"])][:3]
        if reasons:  # no supported reason -> not sent
            outside = dealbreaker(job, strict) if relaxed else None
            out.append(Match(job, min(v.fit_score, 10), reasons, [m for m in v.missing if m.strip()][:4], outside))
    out.sort(key=lambda m: -m.score)
    return out[: config.MATCHES_PER_DAY]


def save_matches(conn, user_id: int, matches: list[Match]) -> list[tuple[int, Match]]:
    saved = []
    for m in matches:
        row = conn.execute(
            """insert into matches (user_id, job_id, score, reasons, missing) values (%s, %s, %s, %s, %s)
               on conflict (user_id, job_id) do nothing returning id""",
            (user_id, m.job["id"], m.score, Jsonb(m.reasons), Jsonb(m.missing)),
        ).fetchone()
        if row:
            saved.append((row["id"], m))
    return saved


def _short(s: str, n: int = 220) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def card_html(m: Match) -> str:
    """Telegram HTML card. Every item is length-capped, so the message stays far below Telegram's 4096 limit."""
    e = html.escape
    j, f = m.job, m.job.get("fields") or {}
    where = e(_short(j["location"] or "Location not listed", 80))
    mode = f.get("location_type", "unknown")
    lines = [
        f"<b>{e(_short(j['title'], 120))}</b> · {e(_short(j['company_name'], 60))}",
        f"📍 {where}" + (f" · {mode}" if mode != "unknown" else ""),
        f"Fit: {m.score}/10",
        *([f"⚠️ Outside your filters ({e(m.outside)})"] if m.outside else []),
        "",
        "<b>Why it fits</b>",
        *[f"• {e(_short(r['claim']))} <i>(“{e(_short(r['resume_evidence'], 120))}”)</i>" for r in m.reasons[:3]],
    ]
    if m.missing:
        lines += ["", "<b>What's missing</b>", *[f"• {e(_short(x))}" for x in m.missing[:4]]]
    lines += ["", f'<a href="{e(j["url"], quote=True)}">View and apply</a>']
    return "\n".join(lines)
