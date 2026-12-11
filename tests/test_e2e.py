"""End-to-end against a real Postgres (docker compose up -d) and real embeddings, with the LLM faked.

Uses its own database (matchwise_test), never DATABASE_URL.
"""

import asyncio
import json
import os
from types import SimpleNamespace

import psycopg
import pytest

from matchwise import agent, bot, config, db, evals, ingest, llm, match, service
from matchwise.models import JobFields, JobVerdict, Profile, Reason, Skill, Verdicts
from matchwise.sources import Posting

SERVER = os.getenv("TEST_DATABASE_SERVER", "postgresql://matchwise:matchwise@localhost:5433")
TEST_DB = f"{SERVER}/matchwise_test"

RESUME = (
    "Asha Rao. Final-year B.Tech CSE, graduating 2026. Built a FastAPI service with PostgreSQL and Redis serving 2,000 users. "
    "Trained a PyTorch model for resume classification with 91% accuracy. Python, SQL, Docker, React. "
    "Interned at a Bengaluru startup building data pipelines in Airflow. Smart India Hackathon finalist."
)


@pytest.fixture()
def conn(monkeypatch):
    try:
        with psycopg.connect(f"{SERVER}/postgres", autocommit=True, connect_timeout=3) as admin:
            if not admin.execute("select 1 from pg_database where datname = 'matchwise_test'").fetchone():
                admin.execute("create database matchwise_test")
    except psycopg.OperationalError:
        pytest.skip("Postgres not running: docker compose up -d")
    monkeypatch.setattr(config, "DATABASE_URL", TEST_DB)
    with psycopg.connect(TEST_DB, autocommit=True) as c:
        c.execute("drop table if exists messages, matches, users, jobs cascade")
    db.init_db()
    with db.connect() as c:
        yield c


def p(company, ext_id, title, location="Bengaluru, India", description="Python backend work with PostgreSQL and FastAPI APIs."):
    return Posting("greenhouse", company, company.title(), ext_id, title, location, False, f"https://jobs/{company}/{ext_id}", description, None)


POSTINGS = [
    p("acme", "1", "Backend Engineer Intern"),
    p("acme", "2", "Data Engineering Intern", description="Airflow pipelines, SQL, Python."),
    p("acme", "3", "Machine Learning Intern", description="PyTorch models, Python, SQL."),
    p("paysafe", "4", "Backend Intern", description="Payments APIs in Python and PostgreSQL."),
    p("beta", "5", "Frontend Intern", description="React and TypeScript."),
    p("beta", "6", "Senior Staff Engineer"),  # not relevant: never stored
    p("gamma", "7", "Sales Associate", description="Cold calling and CRM."),
]


def fake_extract(title, company, location, description):
    return JobFields(
        summary=f"{title} at {company}", role_family="sales" if "Sales" in title else "backend",
        seniority="intern", is_internship="Intern" in title, min_years_experience=0,
        industry="fintech" if company == "Paysafe" else "devtools", location_type="onsite", locations=["Bengaluru"],
        skills_required=["Python", "SQL"], skills_nice=[], eligible_grad_years=[], visa_sponsorship="unknown", compensation="",
    )


def fake_judge(profile, prefs, resume_text, jobs):
    verdicts = []
    for j in jobs:
        score = 2 if "Sales" in j["title"] else 8
        reasons = [Reason(claim="Has built backend services", resume_evidence="Built a FastAPI service with PostgreSQL"),
                   Reason(claim="Invented claim", resume_evidence="Worked at Google for five years")]
        verdicts.append(JobVerdict(job_id=j["id"], fit_score=score, reasons=reasons, missing=["Go not on resume"]))
    verdicts.append(JobVerdict(job_id=999999, fit_score=10, reasons=reasons, missing=[]))  # hallucinated id: ignored
    return Verdicts(verdicts=verdicts)


PROFILE = Profile(
    name="Asha Rao", headline="Final-year CSE student, backend and ML projects", seniority="student", years_experience=0.5,
    grad_year=2026, skills=[Skill(name="Python", evidence="Python, SQL"), Skill(name="FastAPI", evidence="FastAPI service")],
    roles_suggested=["Backend Engineer Intern", "Data Engineering Intern"], locations=["Bengaluru"], summary="Backend and ML.",
).model_dump()


@pytest.fixture()
def pipeline(conn, monkeypatch):
    monkeypatch.setattr(llm, "extract_job", fake_extract)
    monkeypatch.setattr(llm, "judge_matches", fake_judge)
    stats = ingest.store(conn, [("greenhouse", "acme", POSTINGS[:3]), ("greenhouse", "paysafe", POSTINGS[3:4]),
                                ("greenhouse", "beta", POSTINGS[4:6]), ("greenhouse", "gamma", POSTINGS[6:]), ("lever", "down", None)])
    assert stats == {"boards": 4, "failed": 1, "relevant": 6, "new": 6, "closed": 0}
    assert ingest.parse_jobs(conn)["parsed"] == 6
    assert ingest.embed_jobs(conn) == 6
    user = service.get_or_create_user(conn, 111, "Asha")
    conn.execute("update users set profile = %s, resume_text = %s where id = %s", (psycopg.types.json.Jsonb(PROFILE), RESUME, user["id"]))
    return conn.execute("select * from users where id = %s", (user["id"],)).fetchone()


def test_matching_end_to_end(conn, pipeline):
    user = pipeline
    found = match.find_matches(conn, user)
    titles = [m.job["title"] for m in found]
    assert "Sales Associate" not in titles  # score 2 < MIN_FIT
    assert sum(m.job["company"] == "acme" for m in found) <= 2  # diversity cap
    assert all(len(m.reasons) == 1 and m.reasons[0]["claim"] == "Has built backend services" for m in found)  # ungrounded dropped
    assert all(m.job["id"] != 999999 for m in found)

    saved = match.save_matches(conn, user["id"], found)
    assert len(saved) == len(found) > 0
    again = match.find_matches(conn, user)
    assert not {m.job["id"] for m in again} & {m.job["id"] for m in found}  # never sent twice

    conn.execute("update users set prefs = %s where id = %s", (psycopg.types.json.Jsonb({"exclude_industries": ["fintech"]}), user["id"]))
    user = conn.execute("select * from users where id = %s", (user["id"],)).fetchone()
    assert all(j["company"] != "paysafe" for j in match.candidates(conn, user, exclude_sent=False))

    for mode in evals.MODES:
        assert match.candidates(conn, user, mode, exclude_sent=False)


def test_unchanged_jobs_are_not_reparsed_and_missing_jobs_close(conn, pipeline):
    assert ingest.parse_jobs(conn)["parsed"] == 0
    stats = ingest.store(conn, [("greenhouse", "acme", POSTINGS[:2]), ("greenhouse", "paysafe", None)])
    assert stats["closed"] == 1  # acme/3 vanished; paysafe failed, so its job stays open
    open_ids = {r["ext_id"] for r in conn.execute("select ext_id from jobs where closed_at is null")}
    assert "3" not in open_ids and "4" in open_ids
    changed = p("acme", "1", "Backend Engineer Intern", description="Now with Kafka.")
    ingest.store(conn, [("greenhouse", "acme", [changed, POSTINGS[1]])])
    assert ingest.parse_jobs(conn)["parsed"] == 1


class FakeToolCall:
    def __init__(self, id, name, args):
        self.id, self.function = id, SimpleNamespace(name=name, arguments=json.dumps(args))

    def model_dump(self, exclude_none=False):
        return {"id": self.id, "type": "function", "function": {"name": self.function.name, "arguments": self.function.arguments}}


class FakeGroq:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content, tool_calls = self.script.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))])


def test_agent_saves_prefs_and_finds_matches(conn, pipeline, monkeypatch):
    fake = FakeGroq([
        (None, [FakeToolCall("c1", "update_preferences", {"exclude_industries": ["fintech"], "work_modes": ["onsite", "hybrid"]})]),
        (None, [FakeToolCall("c2", "find_matches", {})]),
        ("Saved: no fintech, onsite or hybrid. Sent you some matches.", None),
    ])
    monkeypatch.setattr(llm, "client", lambda: fake)
    reply, pairs = service.chat(111, "Asha", "no fintech please, and show me jobs")
    assert reply.startswith("Saved")
    assert pairs and all(m.job["company"] != "paysafe" for _, m in pairs)
    prefs = conn.execute("select prefs from users where telegram_id = 111").fetchone()["prefs"]
    assert prefs["exclude_industries"] == ["fintech"] and prefs["work_modes"] == ["onsite", "hybrid"]
    tool_msgs = [m for m in fake.calls[-1]["messages"] if m["role"] == "tool"]
    assert tool_msgs[0]["content"].startswith("saved:") and tool_msgs[1]["content"].startswith("sent")
    history = conn.execute("select role, content from messages order by id").fetchall()
    assert [h["role"] for h in history] == ["user", "assistant"]


def test_agent_rejects_bad_tool_input(conn, pipeline):
    user = pipeline
    assert agent.run_tool(conn, user, "update_preferences", "{not json", []).startswith("error")
    assert agent.run_tool(conn, user, "update_preferences", '{"work_modes": ["moon"]}', []).startswith("error")
    assert agent.run_tool(conn, user, "nope", "{}", []).startswith("error")


def test_empty_search_explains_which_filters_removed_jobs(conn, pipeline):
    user = {**pipeline, "prefs": {"work_modes": ["remote"]}}  # every fake job is on-site
    out = agent.run_tool(conn, user, "find_matches", "{}", [], find_matches=lambda c, u: [])
    assert "6 open jobs searched, 0 pass" in out and "work mode: onsite (6)" in out


def test_relaxed_search_labels_the_broken_filter_but_keeps_exclusions(conn, pipeline):
    user = {**pipeline, "prefs": {"work_modes": ["remote"], "exclude_industries": ["fintech"]}}  # every fake job is on-site
    assert match.find_matches(conn, user) == []
    relaxed = match.find_matches(conn, user, relaxed=True)
    assert relaxed and all(m.outside == "work mode: onsite" for m in relaxed)
    assert all(m.job["company"] != "paysafe" for m in relaxed)  # hard exclusion still holds
    assert "Outside your filters (work mode: onsite)" in match.card_html(relaxed[0])


def test_feedback_digest_eval_and_delete(conn, pipeline, monkeypatch, tmp_path):
    sent = []

    class FakeBot:
        def __init__(self, token, request=None):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            pass

        async def send_message(self, chat_id, text, **kw):
            sent.append((chat_id, text, kw["reply_markup"]))

    monkeypatch.setattr(bot, "Bot", FakeBot)
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "test-token")
    stats = asyncio.run(bot.digest())
    assert stats["users"] == 1 and stats["sent"] == len(sent) > 0
    match_id = int(sent[0][2].inline_keyboard[0][0].callback_data.split(":")[1])
    assert service.set_feedback(222, match_id, 1) is False  # someone else's match
    assert service.set_feedback(111, match_id, -1) is True

    labels = tmp_path / "labels.jsonl"
    keys = [evals.job_key(j) for j in match.candidates(conn, pipeline, exclude_sent=False)]
    labels.write_text("\n".join(json.dumps({"telegram_id": 111, "job_key": k, "label": 2 if i == 0 else 0}) for i, k in enumerate(keys)))
    result = evals.evaluate(conn, labels)
    assert set(result) == set(evals.MODES) and result["hybrid"]["ndcg@10"] == 1.0

    assert "fintech" not in service.prefs_text(111)
    assert service.delete_user(111) is True
    assert conn.execute("select count(*) as n from matches").fetchone()["n"] == 0


def test_bad_pdf_is_a_friendly_error():
    with pytest.raises(service.ResumeError):
        service.pdf_text(b"not a pdf")


# ---- Telegram handlers, driven with fake updates ----

def make_pdf(text: str) -> bytes:
    import textwrap

    lines = textwrap.wrap(text, 90)
    content = "BT /F1 10 Tf 40 750 Td 12 TL " + " ".join(f"({l}) Tj T*" for l in lines) + " ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode() + "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()


class FakeMessage:
    def __init__(self, text=None, document=None):
        self.text, self.document, self.replies = text, document, []

    async def reply_text(self, text, **kw):
        self.replies.append(text)


class FakeTgBot:
    def __init__(self):
        self.sent = []

    async def send_message(self, chat_id, text, **kw):
        self.sent.append((chat_id, text, kw.get("reply_markup")))

    async def send_chat_action(self, *a, **kw):
        pass


def fake_update(message=None, query=None, tg_id=111):
    return SimpleNamespace(effective_user=SimpleNamespace(id=tg_id, full_name="Asha"), effective_message=message,
                           effective_chat=SimpleNamespace(id=tg_id), callback_query=query)


def test_bot_handlers(conn, monkeypatch):
    monkeypatch.setattr(llm, "extract_job", fake_extract)
    monkeypatch.setattr(llm, "judge_matches", fake_judge)
    monkeypatch.setattr(llm, "parse_resume", lambda text: Profile.model_validate(PROFILE))
    ingest.store(conn, [("greenhouse", "acme", POSTINGS[:3]), ("greenhouse", "beta", POSTINGS[4:5])])
    ingest.parse_jobs(conn)
    ingest.embed_jobs(conn)
    tg = FakeTgBot()
    ctx = SimpleNamespace(bot=tg)

    async def flow():
        msg = FakeMessage("/start")
        await bot.start(fake_update(msg), ctx)
        assert "Send me your resume" in msg.replies[0]

        msg = FakeMessage()
        await bot.matches_cmd(fake_update(msg), ctx)
        assert msg.replies == ["Send me your resume as a PDF first."]

        def doc(data):
            async def download():
                return bytearray(data)

            async def get_file():
                return SimpleNamespace(download_as_bytearray=download)

            return SimpleNamespace(file_size=len(data), get_file=get_file)

        msg = FakeMessage(document=doc(b"garbage"))
        await bot.on_pdf(fake_update(msg), ctx)
        assert "couldn't open that PDF" in msg.replies[-1]

        msg = FakeMessage(document=doc(make_pdf(RESUME)))
        await bot.on_pdf(fake_update(msg), ctx)
        assert "Final-year CSE student" in msg.replies[-1]
        assert "FastAPI service" in conn.execute("select resume_text from users where telegram_id = 111").fetchone()["resume_text"]

        msg = FakeMessage()
        await bot.matches_cmd(fake_update(msg), ctx)
        assert tg.sent and all(chat == 111 for chat, _, _ in tg.sent)
        card_markup = tg.sent[0][2]
        match_id = int(card_markup.inline_keyboard[0][1].callback_data.split(":")[1])

        edits = []

        async def answer():
            pass

        async def edit(markup):
            edits.append(markup)

        query = SimpleNamespace(data=f"fb:{match_id}:-1", from_user=SimpleNamespace(id=111), answer=answer, edit_message_reply_markup=edit)
        await bot.on_feedback(fake_update(query=query), ctx)
        assert edits and "What was wrong" in tg.sent[-1][1]
        forged = SimpleNamespace(data=f"fb:{match_id}:1", from_user=SimpleNamespace(id=999), answer=answer, edit_message_reply_markup=edit)
        await bot.on_feedback(fake_update(query=forged, tg_id=999), ctx)
        assert len(edits) == 1  # someone else's match: ignored
        bad = SimpleNamespace(data="fb:oops", from_user=SimpleNamespace(id=111), answer=answer, edit_message_reply_markup=edit)
        await bot.on_feedback(fake_update(query=bad), ctx)

        msg = FakeMessage()
        await bot.prefs_cmd(fake_update(msg), ctx)
        assert "Final-year CSE student" in msg.replies[-1]

        msg = FakeMessage()
        await bot.delete_cmd(fake_update(msg), ctx)
        assert msg.replies[-1].startswith("Deleted")

    asyncio.run(flow())
    assert conn.execute("select feedback from matches").fetchall() == []  # deleted with the user


def test_undelivered_matches_are_forgotten_and_sends_retry(conn, pipeline, monkeypatch):
    from telegram.error import TimedOut

    monkeypatch.setattr(bot, "RETRY_DELAY", 0)
    pairs = match.save_matches(conn, pipeline["id"], match.find_matches(conn, pipeline))
    assert pairs

    class FlakyBot(FakeTgBot):
        def __init__(self, failures):
            super().__init__()
            self.failures = failures

        async def send_message(self, chat_id, text, **kw):
            if self.failures:
                self.failures -= 1
                raise TimedOut()
            await super().send_message(chat_id, text, **kw)

    flaky = FlakyBot(failures=2)  # fails twice, third try works
    asyncio.run(bot.send_matches(flaky, 111, pairs[:1]))
    assert len(flaky.sent) == 1

    dead = FlakyBot(failures=99)
    with pytest.raises(TimedOut):
        asyncio.run(bot.send_matches(dead, 111, pairs))
    left = conn.execute("select count(*) as n from matches").fetchone()["n"]
    assert left == 0  # none delivered by `dead`, so all are free to be sent again
    assert match.find_matches(conn, pipeline)  # and they come back
