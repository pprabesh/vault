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
