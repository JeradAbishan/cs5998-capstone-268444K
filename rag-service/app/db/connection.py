from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from app.core.config import database_url


def connect(dsn):
    return psycopg.connect(dsn, row_factory=dict_row, connect_timeout=5)


def initialize(dsn):
    with connect(dsn) as db:
        db.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))


if __name__ == "__main__":
    initialize(database_url())
    print("PostgreSQL legal index initialized.")
