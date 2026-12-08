from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from . import config


def init_db() -> None:
    sql = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(config.DATABASE_URL, autocommit=True) as conn:
        conn.execute(sql)


def connect() -> psycopg.Connection:
    conn = psycopg.connect(config.DATABASE_URL, autocommit=True, row_factory=dict_row)
    try:
        register_vector(conn)
    except psycopg.ProgrammingError as e:
        conn.close()
        raise SystemExit("Database not initialised: run `uv run matchwise init-db` first.") from e
    return conn
