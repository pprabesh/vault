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
DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://vault:vault@localhost:5433/vault")
