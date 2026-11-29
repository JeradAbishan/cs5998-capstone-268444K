import os
from pathlib import Path

from dotenv import load_dotenv

SERVICE_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = SERVICE_ROOT / "model" / "legal_retrieval_router.joblib"

load_dotenv(SERVICE_ROOT / ".env")


def database_url():
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise ValueError("Set DATABASE_URL and initialize the database.")
    # libpq accepts PostgreSQL URIs without SQLAlchemy's driver suffix.
    for scheme in ("postgresql+asyncpg://", "postgresql+psycopg://"):
        if dsn.startswith(scheme):
            return "postgresql://" + dsn[len(scheme):]
    return dsn
