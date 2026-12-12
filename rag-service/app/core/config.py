import os
from pathlib import Path

from dotenv import load_dotenv

SERVICE_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(SERVICE_ROOT / ".env")

MODEL_DIR = SERVICE_ROOT / "model"
ROUTER_V1_PATH = MODEL_DIR / "legal_retrieval_router.joblib"      # Milestone 2: rubric labels
ROUTER_V2_PATH = MODEL_DIR / "legal_retrieval_router_v2.joblib"   # Milestone 3: measured, cost-sensitive
# ROUTER_PATH may point at either file (relative paths resolve against the service root).
MODEL_PATH = SERVICE_ROOT / os.getenv("ROUTER_PATH", str(ROUTER_V2_PATH))


def database_url():
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise ValueError("Set DATABASE_URL and initialize the database.")
    # libpq accepts PostgreSQL URIs without SQLAlchemy's driver suffix.
    for scheme in ("postgresql+asyncpg://", "postgresql+psycopg://"):
        if dsn.startswith(scheme):
            return "postgresql://" + dsn[len(scheme):]
    return dsn
