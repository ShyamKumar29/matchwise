"""Fast tests: no network, no database, no LLM."""

from matchwise.evals import ndcg, precision
from matchwise.llm import strict_schema
from matchwise.match import Match, card_html, dealbreaker, grounded, query_terms, rrf
from matchwise.models import Profile, Verdicts
from matchwise.sources import Posting, _ashby, _greenhouse, _lever, html_to_text, is_relevant


def posting(title="Software Engineer Intern", location="Bengaluru, India", remote=False):
    return Posting("greenhouse", "acme", "Acme", "1", title, location, remote, "https://x", "desc", None)


def test_html_to_text_handles_greenhouse_double_escaping():
    assert html_to_text("&lt;p&gt;Build &amp;amp; ship&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Python&lt;/li&gt;&lt;/ul&gt;") == "Build & ship\nPython"


def test_relevance_rules():
    assert is_relevant(posting())
    assert is_relevant(posting("Associate Product Manager"))  # early-career beats "manager"
    assert not is_relevant(posting("Senior Backend Engineer"))
    assert not is_relevant(posting("Software Engineer II"))
    assert not is_relevant(posting(location="San Francisco, CA"))
    assert is_relevant(posting(location="Remote"))
    assert is_relevant(posting(location="Remote - India"))
    assert not is_relevant(posting(location="Remote (Canada)"))
    assert not is_relevant(posting(location="New York, NY", remote=True))
    assert not is_relevant(posting(location="Ontario - Remote"))
    assert not is_relevant(posting(location="MY-Malaysia-Remote"))
    assert is_relevant(posting(location="Remote, Global"))
    assert is_relevant(posting(location="", remote=True))
    assert not is_relevant(posting("Program Management - DGM"))


class FakeResp:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


class FakeClient:
    def __init__(self, data):
        self.data = data

    def get(self, *a, **k):
        return FakeResp(self.data)


def test_normalizers():
    gh = _greenhouse(FakeClient({"jobs": [{"id": 7, "title": " SWE Intern ", "absolute_url": "u", "location": {"name": "Remote"},
                                          "content": "&lt;p&gt;Hi&lt;/p&gt;", "first_published": "2026-11-06T10:32:55-05:00"}]}), "acme", "Acme")
    assert (gh[0].ext_id, gh[0].title, gh[0].remote, gh[0].description) == ("7", "SWE Intern", True, "Hi")
    assert gh[0].posted_at.year == 2026
    lv = _lever(FakeClient([{"id": "a", "text": "Data Intern", "hostedUrl": "u", "workplaceType": "remote", "createdAt": 1786469891368,
                             "categories": {"location": "Pune", "allLocations": ["Pune", "Mumbai"]}, "descriptionPlain": "About",
                             "lists": [{"text": "You will", "content": "<li>code</li>"}], "additionalPlain": "EOE"}]), "acme", "Acme")
    assert lv[0].location == "Pune; Mumbai" and lv[0].remote and "You will\ncode" in lv[0].description
    ab = _ashby(FakeClient({"jobs": [{"id": "b", "title": "ML Intern", "jobUrl": "u", "location": "Bengaluru", "isRemote": False,
                                      "secondaryLocations": [{"location": "Remote (India)"}], "descriptionPlain": "Text", "publishedAt": "2026-04-07T17:12:35.753+00:00"},
                                     {"id": "c", "title": "Hidden", "isListed": False}]}), "acme", "Acme")
    assert len(ab) == 1 and ab[0].location == "Bengaluru; Remote (India)"


def test_strict_schema_keeps_fields_named_title_and_requires_everything():
    s = strict_schema(Verdicts)
    item = s["properties"]["verdicts"]["items"]
    assert item["additionalProperties"] is False and set(item["required"]) == set(item["properties"])
    assert item["properties"]["reasons"]["items"]["additionalProperties"] is False
    assert "$defs" not in s and "title" not in s
    p = strict_schema(Profile)
    assert p["properties"]["skills"]["items"]["required"] == ["name", "evidence"]


def test_rrf_rewards_agreement():
    assert rrf([1, 2, 3], [3, 1, 4])[:2] == [1, 3]
    assert rrf() == []


def test_query_terms_strips_operators():
    q = query_terms({"skills": [{"name": "C++"}, {"name": "-Docker"}, {"name": 'say "hi"'}], "roles_suggested": ["Backend Engineer"]}, {})
    assert q == '"Backend Engineer" or C++ or Docker or "say hi"'


JOB = {"title": "Backend Engineer Intern", "company": "acme", "company_name": "Acme Pay", "location": "Bangalore, India", "remote": False,
       "fields": {"industry": "fintech", "location_type": "onsite", "is_internship": True, "locations": ["Bangalore"]}}


def test_dealbreakers():
    assert dealbreaker(JOB, {}) is None
    assert dealbreaker(JOB, {"exclude_industries": ["FinTech"]}) == "industry: FinTech"
    assert dealbreaker(JOB, {"exclude_companies": ["acme"]}) == "company: acme"
    assert dealbreaker(JOB, {"exclude_keywords": ["intern"]}) == "keyword: intern"
    assert dealbreaker(JOB, {"exclude_keywords": ["end"]}) is None  # whole words only
    assert dealbreaker(JOB, {"work_modes": ["remote"]}) == "work mode: onsite"
    assert dealbreaker(JOB, {"no_internships": True}) == "internship"
    assert dealbreaker(JOB, {"locations": ["Bengaluru"]}) is None  # alias
    assert dealbreaker(JOB, {"locations": ["Pune"]}) == "location"
    assert dealbreaker({**JOB, "location": "Gurugram"}, {"locations": ["NCR"]}) is None
    remote_job = {**JOB, "location": "Remote", "fields": {**JOB["fields"], "location_type": "remote"}}
    assert dealbreaker(remote_job, {"locations": ["Pune"]}) is None
    assert dealbreaker(remote_job, {"locations": ["Pune"], "work_modes": ["onsite"]}) == "work mode: remote"


def test_grounded():
    resume = "Built a FastAPI service with PostgreSQL and Redis; 2nd place at Smart India Hackathon."
    assert grounded("FastAPI service with PostgreSQL", resume)
    assert not grounded("Led a team of 10 at Google", resume)
    assert not grounded("", resume)


def test_card_escapes_html_and_stays_short():
    m = Match({**JOB, "title": "<script>x</script>" * 50, "url": 'https://a.com/?q="x"&y=1'}, 8,
              [{"claim": "Knows <b>SQL</b>", "resume_evidence": "SQL & Python"}] * 5, ["Go not on resume"] * 9)
    card = card_html(m)
    assert "<script>" not in card and "&lt;b&gt;SQL&lt;/b&gt;" in card and "SQL &amp; Python" in card
    assert 'href="https://a.com/?q=&quot;x&quot;&amp;y=1"' in card
    assert len(card) < 2000 and card.count("•") == 7


def test_metrics():
    assert ndcg([2, 1, 0], [2, 1, 0]) == 1.0
    assert ndcg([0, 0], [2]) == 0.0
    assert precision([1, 0, 2, 0, 0]) == 0.4
