import argparse
import asyncio
import logging
import sys

from . import db


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # httpx logs every URL at INFO, and Telegram URLs contain the bot token.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    p = argparse.ArgumentParser(prog="matchwise", description="Job-matching agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db", help="create tables (safe to re-run)")
    sub.add_parser("ingest", help="fetch job boards into the database")
    sp = sub.add_parser("parse", help="LLM-parse unparsed jobs")
    sp.add_argument("--limit", type=int)
    sub.add_parser("embed", help="embed parsed jobs")
    sub.add_parser("digest", help="send today's matches to every user")
    sub.add_parser("daily", help="init-db + ingest + parse + embed + digest (the cron job)")
    sub.add_parser("bot", help="run the Telegram bot")
    sub.add_parser("stats", help="show counts")
    sl = sub.add_parser("label", help="hand-label jobs for one user (evals)")
    sl.add_argument("--user", type=int, required=True, help="Telegram id")
    sl.add_argument("--n", type=int, default=20)
    sub.add_parser("eval", help="score retrieval variants against your labels")
    args = p.parse_args()

    if args.cmd == "init-db":
        db.init_db()
        print("database ready")
    elif args.cmd == "bot":
        from . import bot

        bot.run()
    elif args.cmd == "digest":
        from . import bot

        asyncio.run(bot.digest())
    elif args.cmd == "daily":
        from . import bot, ingest

        db.init_db()
        with db.connect() as conn:
            ingest.ingest(conn)
            ingest.parse_jobs(conn)
            ingest.embed_jobs(conn)
        asyncio.run(bot.digest())
    else:
        with db.connect() as conn:
            run_db_command(args, conn)


def run_db_command(args, conn) -> None:
    from . import evals, ingest

    if args.cmd == "ingest":
        print(ingest.ingest(conn))
    elif args.cmd == "parse":
        print(ingest.parse_jobs(conn, args.limit))
    elif args.cmd == "embed":
        print(f"embedded {ingest.embed_jobs(conn)} jobs")
    elif args.cmd == "stats":
        row = conn.execute(
            """select (select count(*) from jobs where closed_at is null) as open_jobs,
                      (select count(*) from jobs where closed_at is null and fields is not null) as parsed,
                      (select count(*) from jobs where closed_at is null and embedding is not null) as embedded,
                      (select count(*) from users) as users,
                      (select count(*) from users where profile is not null) as users_with_resume,
                      (select count(*) from matches) as matches_sent,
                      (select count(*) from matches where feedback = 1) as thumbs_up,
                      (select count(*) from matches where feedback = -1) as thumbs_down"""
        ).fetchone()
        for k, v in row.items():
            print(f"{k:>18}: {v}")
    elif args.cmd == "label":
        evals.label(conn, args.user, args.n)
    elif args.cmd == "eval":
        evals.evaluate(conn)


if __name__ == "__main__":
    main()
