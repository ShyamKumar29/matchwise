"""Fetch postings from public ATS job boards (no API key) and keep the ones worth parsing."""

import csv
import html
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

log = logging.getLogger(__name__)


@dataclass
class Posting:
    source: str
    company: str
    company_name: str
    ext_id: str
    title: str
    location: str
    remote: bool
    url: str
    description: str
    posted_at: datetime | None


def load_companies(path: str) -> list[tuple[str, str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("ats") and not r["ats"].startswith("#")]
    return [(r["ats"].strip(), r["token"].strip(), (r.get("name") or r["token"]).strip()) for r in rows]


_BLOCK_END = re.compile(r"(?i)<br\s*/?>|</(p|li|h\d|div|ul|ol|tr)>")
_TAG = re.compile(r"<[^>]+>")


def html_to_text(s: str | None) -> str:
    s = html.unescape(s or "")  # Greenhouse double-escapes its HTML
    s = _TAG.sub(" ", _BLOCK_END.sub("\n", s))
    return clean(html.unescape(s))


def clean(s: str | None) -> str:
    s = (s or "").replace("�", "").replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _dt(value) -> datetime | None:
    if not value:
        return None
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value / 1000, tz=timezone.utc)
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, OSError):
        return None


INDIA = re.compile(
    r"\b(india|bengaluru|bangalore|gurugram|gurgaon|delhi|noida|mumbai|pune|hyderabad|chennai|kolkata|"
    r"ahmedabad|jaipur|kochi|coimbatore|chandigarh|indore)\b",
    re.I,
)
REMOTE = re.compile(r"\b(remote|anywhere|worldwide|global|distributed)\b", re.I)
# What may sit next to "remote" for a role to count as open to India: nothing, or global words.
UNRESTRICTED = re.compile(r"\b(remote|anywhere|worldwide|global|distributed|apac|asia)\b|[\s,;:/()|\-–]", re.I)
SENIOR = re.compile(
    r"\b(senior|sr|staff|principal|lead|manager|director|head|vp|avp|svp|evp|dgm|agm|vice president|architect|chief|ii|iii|iv)\b",
    re.I,
)
EARLY = re.compile(r"\b(intern|internship|graduate|new grad|entry|junior|associate|trainee|apprentice|fresher|campus)\b", re.I)


def is_relevant(p: Posting) -> bool:
    """Early-career roles in India or remote with no country limit. Cheap rules, so the LLM only sees these."""
    if SENIOR.search(p.title) and not EARLY.search(p.title):
        return False
    if INDIA.search(p.location):
        return True
    return (p.remote or bool(REMOTE.search(p.location))) and not UNRESTRICTED.sub("", p.location)


def _greenhouse(client: httpx.Client, token: str, name: str) -> list[Posting]:
    r = client.get(f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs", params={"content": "true"})
    r.raise_for_status()
    out = []
    for j in r.json().get("jobs", []):
        loc = (j.get("location") or {}).get("name") or ""
        out.append(Posting(
            "greenhouse", token, name, str(j["id"]), clean(j.get("title")), clean(loc), bool(REMOTE.search(loc)),
            j.get("absolute_url") or "", html_to_text(j.get("content")), _dt(j.get("first_published") or j.get("updated_at")),
        ))
    return out


def _lever(client: httpx.Client, token: str, name: str) -> list[Posting]:
    r = client.get(f"https://api.lever.co/v0/postings/{token}", params={"mode": "json"})
    r.raise_for_status()
    out = []
    for j in r.json():
        cats = j.get("categories") or {}
        locs = [cats.get("location") or "", *(cats.get("allLocations") or [])]
        loc = "; ".join(dict.fromkeys(x for x in locs if x))
        parts = [j.get("descriptionPlain") or ""]
        parts += [f"{l.get('text', '')}\n{html_to_text(l.get('content'))}" for l in j.get("lists") or []]
        parts.append(j.get("additionalPlain") or "")
        out.append(Posting(
            "lever", token, name, str(j["id"]), clean(j.get("text")), clean(loc),
            j.get("workplaceType") == "remote" or bool(REMOTE.search(loc)),
            j.get("hostedUrl") or "", clean("\n\n".join(parts)), _dt(j.get("createdAt")),
        ))
    return out


def _ashby(client: httpx.Client, token: str, name: str) -> list[Posting]:
    r = client.get(f"https://api.ashbyhq.com/posting-api/job-board/{token}")
    r.raise_for_status()
    out = []
    for j in r.json().get("jobs", []):
        if j.get("isListed") is False:
            continue
        locs = [j.get("location") or "", *[s.get("location") or "" for s in j.get("secondaryLocations") or []]]
        loc = "; ".join(dict.fromkeys(x for x in locs if x))
        remote = bool(j.get("isRemote")) or (j.get("workplaceType") or "").lower() == "remote"
        out.append(Posting(
            "ashby", token, name, str(j["id"]), clean(j.get("title")), clean(loc), remote,
            j.get("jobUrl") or "", clean(j.get("descriptionPlain")) or html_to_text(j.get("descriptionHtml")),
            _dt(j.get("publishedAt")),
        ))
    return out


FETCHERS = {"greenhouse": _greenhouse, "lever": _lever, "ashby": _ashby}


def fetch_all(companies: list[tuple[str, str, str]]) -> list[tuple[str, str, list[Posting] | None]]:
    """Returns (ats, token, postings); postings is None when that board failed, so we don't close its jobs."""
    with httpx.Client(timeout=40, follow_redirects=True, headers={"User-Agent": "matchwise/0.1"}) as client:

        def one(c):
            ats, token, name = c
            if ats not in FETCHERS:
                log.warning("unknown ats %r for %s", ats, token)
                return ats, token, None
            try:
                return ats, token, FETCHERS[ats](client, token, name)
            except (httpx.HTTPError, ValueError, KeyError) as e:
                log.warning("board %s/%s failed: %s", ats, token, e)
                return ats, token, None

        with ThreadPoolExecutor(8) as ex:
            return list(ex.map(one, companies))
