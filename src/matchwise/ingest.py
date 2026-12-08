"""The morning read: fetch boards -> store relevant postings -> LLM-parse -> embed."""

import hashlib
import logging

from psycopg.types.json import Jsonb

from . import config, embed, llm
from .sources import fetch_all, is_relevant, load_companies

log = logging.getLogger(__name__)

UPSERT = """
insert into jobs (source, company, company_name, ext_id, title, location, remote, url, description, posted_at, content_hash)
values (%(source)s, %(company)s, %(company_name)s, %(ext_id)s, %(title)s, %(location)s, %(remote)s, %(url)s,
        %(description)s, %(posted_at)s, %(content_hash)s)
on conflict (source, company, ext_id) do update set
  company_name = excluded.company_name, title = excluded.title, location = excluded.location,
  remote = excluded.remote, url = excluded.url, description = excluded.description,
  posted_at = coalesce(excluded.posted_at, jobs.posted_at), content_hash = excluded.content_hash,
  last_seen = now(), closed_at = null
returning (xmax = 0) as inserted
"""


def content_hash(title: str, location: str, description: str) -> str:
    return hashlib.sha256(f"{title}\n{location}\n{description}".encode()).hexdigest()


def store(conn, results) -> dict:
    stats = {"boards": 0, "failed": 0, "relevant": 0, "new": 0, "closed": 0}
    run_start = conn.execute("select now() as t").fetchone()["t"]
    for ats, token, postings in results:
        if postings is None:
            stats["failed"] += 1
            continue
        stats["boards"] += 1
        with conn.transaction():
            for p in postings:
                if not is_relevant(p):
                    continue
                row = conn.execute(UPSERT, {**p.__dict__, "content_hash": content_hash(p.title, p.location, p.description)}).fetchone()
                stats["relevant"] += 1
                stats["new"] += row["inserted"]
            # Gone from a board that loaded fine = closed. Failed boards are skipped above, so they keep their jobs.
            cur = conn.execute(
                "update jobs set closed_at = now() where source = %s and company = %s and last_seen < %s and closed_at is null",
                (ats, token, run_start),
            )
            stats["closed"] += cur.rowcount
    return stats


def ingest(conn) -> dict:
    results = fetch_all(load_companies(config.COMPANIES_FILE))
    stats = store(conn, results)
    log.info("ingest: %s", stats)
    return stats


def parse_jobs(conn, limit: int | None = None) -> dict:
    rows = conn.execute(
        """select id, title, company_name, location, description from jobs
           where closed_at is null and parsed_hash is distinct from content_hash
           order by title ~* '\\m(intern|internship|graduate|new grad|entry|junior|associate|trainee|apprentice|fresher|campus)\\M' desc,
                    coalesce(posted_at, first_seen) desc
           limit %s""",
        (config.PARSE_LIMIT if limit is None else limit,),
    ).fetchall()
    stats = {"parsed": 0, "failed": 0, "rate_limited": False}
    for r in rows:
        try:
            fields = llm.extract_job(r["title"], r["company_name"], r["location"], r["description"])
        except llm.RateLimited as e:
            log.warning("parse: rate limited, stopping for today (%s)", e)
            stats["rate_limited"] = True
            break
        except llm.LLMError as e:
            log.warning("parse: job %s failed: %s", r["id"], e)
            stats["failed"] += 1
            continue
        conn.execute(
            "update jobs set fields = %s, parsed_hash = content_hash, embedding = null where id = %s",
            (Jsonb(fields.model_dump()), r["id"]),
        )
        stats["parsed"] += 1
    remaining = conn.execute(
        "select count(*) as n from jobs where closed_at is null and parsed_hash is distinct from content_hash"
    ).fetchone()["n"]
    stats["still_unparsed"] = remaining
    log.info("parse: %s", stats)
    return stats


def job_text(r: dict) -> str:
    f = r["fields"] or {}
    skills = ", ".join([*f.get("skills_required", []), *f.get("skills_nice", [])])
    return f"{r['title']} at {r['company_name']}. {r['location']}. {f.get('summary', '')} Skills: {skills}. {r['description'][:1500]}"


def embed_jobs(conn) -> int:
    rows = conn.execute(
        "select id, title, company_name, location, description, fields from jobs "
        "where fields is not null and embedding is null and closed_at is null"
    ).fetchall()
    if not rows:
        return 0
    vectors = embed.passages([job_text(r) for r in rows])
    with conn.transaction():
        for r, v in zip(rows, vectors):
            conn.execute("update jobs set embedding = %s where id = %s", (v, r["id"]))
    log.info("embed: %d jobs", len(rows))
    return len(rows)
