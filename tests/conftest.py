import importlib.util
import json

import pytest

from vault.config import DATA_DIR, EVAL_DIR


@pytest.fixture(scope="session")
def gen():
    """The table generator module in data/generate_tables.py."""
    path = DATA_DIR / "generate_tables.py"
    spec = importlib.util.spec_from_file_location("generate_tables", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def tables(gen):
    return gen.build()


@pytest.fixture(scope="session")
def questions():
    with open(EVAL_DIR / "questions.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.fixture(scope="session")
def db_url():
    """A throwaway `vault_test` database next to DATABASE_URL, loaded with the HR tables.

    Tests that need it are skipped when Postgres isn't running.
    """
    import psycopg

    from vault.config import DATABASE_URL
    from vault.load_db import load

    base, _, _ = DATABASE_URL.rpartition("/")
    test_url = f"{base}/vault_test"
    try:
        with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
            exists = conn.execute(
                "SELECT 1 FROM pg_database WHERE datname = 'vault_test'").fetchone()
            if not exists:
                conn.execute("CREATE DATABASE vault_test")
    except psycopg.OperationalError as e:
        pytest.skip(f"Postgres not available: {e}")
    load(test_url)
    return test_url
