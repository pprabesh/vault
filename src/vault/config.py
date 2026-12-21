"""Paths and settings shared by the whole project."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
TABLES_DIR = DATA_DIR / "tables"
EVAL_DIR = DATA_DIR / "eval"
SCHEMA_SQL = ROOT / "db" / "schema.sql"

load_dotenv(ROOT / ".env")
# The owner connection loads tables and builds the index. Answering questions uses
# APP_DATABASE_URL instead: the restricted `vault_app` role, which row-level security applies
# to (db/rls.sql). By default it is the same server and database with that role's login.
DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://vault:vault@localhost:5433/vault")
APP_ROLE = "vault_app"
RLS_SQL = ROOT / "db" / "rls.sql"


def _app_url(owner_url: str) -> str:
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    params = conninfo_to_dict(owner_url)
    params.update(user=APP_ROLE, password=APP_ROLE)
    return make_conninfo(**params)


APP_DATABASE_URL = os.environ.get("APP_DATABASE_URL") or _app_url(DATABASE_URL)
