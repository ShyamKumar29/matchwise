# Matchwise

A Telegram job-search agent for students and early-career people in India. Send it your resume and tell it what you want and what you would never take. Every morning it reads open roles from company job boards and sends you a few that fit. Each match comes with **reasons backed by your own resume** and a list of **what's missing**.

## How it works

```
daily cron (GitHub Actions, 07:00 IST)
  ingest   Greenhouse / Lever / Ashby public APIs → cheap rules keep early-career roles in India or remote
           → Postgres (content hash; postings that disappear are marked closed)
  parse    Groq LLM, strict JSON schema → seniority, skills, work mode, industry …   (skips unchanged postings)
  embed    fastembed bge-small (local, free) → pgvector
  digest   for each user:
             dealbreakers (deterministic filter, can never leak)
             → hybrid retrieval: pgvector cosine + Postgres full-text, fused with Reciprocal Rank Fusion
             → at most 2 per company → LLM judge scores the top 8 (0–10) and writes reasons
             → keep reasons whose evidence is really in the resume → send scores ≥ 6, or nothing ("quiet morning")

Telegram bot (Render, webhook)
  PDF resume → LLM profile · chat → tool-using agent (update_preferences, find_matches) with memory in Postgres
  👍/👎 on each card → stored; the agent turns rejection reasons into new dealbreakers
```

Stack: Python 3.12, PostgreSQL + pgvector, Groq (`openai/gpt-oss-20b` for parsing, `openai/gpt-oss-120b` for judging and chat), fastembed, python-telegram-bot, Docker, GitHub Actions.

## Run it locally

```powershell
docker compose up -d                 # Postgres + pgvector on localhost:5433
copy .env.example .env               # then fill in GROQ_API_KEY and TELEGRAM_BOT_TOKEN
uv sync
uv run matchwise daily               # init DB, fetch jobs, parse, embed, send digests
uv run matchwise bot                 # chat with your bot on Telegram
```

A parse uses about 900 tokens. The free Groq tier (8K tokens per minute) fits about 150 a day (`PARSE_LIMIT`), so the first full parse of the job pool takes 2 to 3 days. Internship and new-grad titles are parsed first. Run `uv run matchwise stats` to watch progress.

## Commands

| Command | What it does |
|---|---|
| `init-db` | Create tables (safe to re-run) |
| `ingest` | Fetch every board in `companies.csv` |
| `parse [--limit N]` | LLM-parse new or changed postings |
| `embed` | Embed parsed postings |
| `digest` | Send today's matches to every user |
| `daily` | All of the above, in order (this is the cron job) |
| `bot` | Run the Telegram bot (polling locally, webhook when `WEBHOOK_URL`/`RENDER_EXTERNAL_URL` is set) |
| `stats` | Counts of jobs, users, matches, feedback |
| `label --user <telegram_id>` | Hand-label candidate jobs for one user (2 great, 1 okay, 0 bad) |
| `eval` | nDCG@10 and P@5 for full-text vs dense vs hybrid retrieval, against your labels |

Bot commands: `/start`, `/matches`, `/prefs`, `/delete` (erases everything stored about you).

## Evals

1. Onboard yourself and a few friends in the bot (with their consent).
2. `uv run matchwise label --user <telegram_id>` labels the union of every variant's top 20, so no variant is favoured.
3. `uv run matchwise eval` prints the comparison table. `labeled@10` shows how much of each top 10 you have labelled. Below about 0.8, label more before trusting the numbers.

Your Telegram id is in the bot's database (`users.telegram_id`), or ask @userinfobot.

## Deploy (free tiers)

1. **Database:** create a Neon project, enable nothing extra (`init-db` runs `create extension vector`), and copy its connection string.
2. **Bot:** on Render, choose New → Blueprint and pick this repo. `render.yaml` defines a free Docker web service, and Render asks for `DATABASE_URL`, `GROQ_API_KEY` and `TELEGRAM_BOT_TOKEN`. Render provides `RENDER_EXTERNAL_URL` and `PORT`, so the bot switches to webhook mode by itself. The free plan sleeps when idle, so the first reply after a quiet spell can take up to a minute.
3. **Daily job:** in the GitHub repo, go to Settings → Secrets → Actions and add the same three secrets. `.github/workflows/daily.yml` runs every day at 07:00 IST. The Actions tab has a "Run workflow" button for a manual run.

Run the bot in one place at a time: local polling removes the Render webhook. Redeploy on Render to set it again.

## Adding companies

Add rows to `companies.csv` (`ats,token,name`). The token is the slug in the board URL: `boards.greenhouse.io/<token>`, `jobs.lever.co/<token>`, `jobs.ashbyhq.com/<token>`. A board that fails to load is skipped, and its jobs are not closed.

## Tests

```powershell
uv run pytest -q
```

The unit tests need nothing. The end-to-end tests use the Docker Postgres (a separate `matchwise_test` database) and real embeddings, with the LLM faked.
