"""Row-level security: the database blocks rows on its own, even for queries with no filter.

These tests connect as `vault_app`, the role the app uses to answer questions, and run raw
SQL with no WHERE clause, as a buggy or careless new query would.
"""

import psycopg
import pytest

from vault.chunking import chunk_all
from vault.config import _app_url
from vault.db import clear_user, set_user
from vault.docs import load_all
from vault.embed import HashEmbedder
from vault.ingest import ingest
from vault.search import MODES, search
from vault.tools import run_tool
from vault.users import User, get_user

EMBEDDER = HashEmbedder()


@pytest.fixture(scope="module")
def app(db_url):
    with psycopg.connect(db_url, autocommit=True) as owner:
        ingest(owner, EMBEDDER, chunk_all(load_all()))
    with psycopg.connect(_app_url(db_url), autocommit=True) as conn:
        yield conn


@pytest.fixture(autouse=True)
def fake_reranker(monkeypatch):
    import vault.search as search_module
    monkeypatch.setattr(search_module, "rerank_scores",
                        lambda q, texts: [float(len(t)) for t in texts])


def count(conn, table):
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_app_role_is_not_privileged(app):
    row = app.execute("SELECT rolsuper, rolbypassrls FROM pg_roles "
                      "WHERE rolname = current_user").fetchone()
    assert row == (False, False)


def test_no_user_means_no_rows(app):
    clear_user(app)
    for table in ("chunks", "employees", "holidays", "pto_balances", "salaries",
                  "salary_bands"):
        assert count(app, table) == 0, table


def test_unfiltered_queries_only_see_the_users_rows(app):
    get_user(app, "E1001")  # Alex, employee
    assert {r[0] for r in app.execute("SELECT DISTINCT access FROM chunks")} == {"everyone"}
    assert count(app, "salaries") == 0 and count(app, "salary_bands") == 0
    assert [r[0] for r in app.execute("SELECT employee_id FROM pto_balances")] == ["E1001"]
    assert count(app, "employees") == 200 and count(app, "holidays") > 0

    get_user(app, "E1003")  # Marcus, manager: his reporting line's PTO, manager chunks
    ids = {r[0] for r in app.execute("SELECT employee_id FROM pto_balances")}
    assert {"E1003", "E1001"} <= ids and "E1004" not in ids
    assert {r[0] for r in app.execute("SELECT DISTINCT access FROM chunks")} == {
        "everyone", "manager"}
    assert count(app, "salaries") == 0

    get_user(app, "E1005")  # Daniel, HR: everything
    assert count(app, "salaries") == 200 and count(app, "pto_balances") == 200
    assert {r[0] for r in app.execute("SELECT DISTINCT access FROM chunks")} == {
        "everyone", "manager", "hr"}


def test_level_column_is_not_readable(app):
    get_user(app, "E1005")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        app.execute("SELECT level FROM employees").fetchall()


def test_app_role_cannot_write(app):
    get_user(app, "E1005")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        app.execute("UPDATE pto_balances SET days_left = 99")


def test_a_forged_role_only_gets_what_its_id_allows(app):
    """The database trusts the session's role (sign-in is out of scope), but the PTO policy
    also checks the reporting line by id. A "manager" with no reports sees only their own."""
    forged = User(id="E1001", name="Alex Rivera", role="manager", office="austin",
                  title="Software Engineer")
    set_user(app, forged)
    ids = {r[0] for r in app.execute("SELECT employee_id FROM pto_balances")}
    assert ids == {"E1001"}  # Alex manages no one, so "manager" adds nothing
    assert count(app, "salaries") == 0


@pytest.mark.parametrize("mode", MODES)
def test_search_works_through_the_app_role(app, mode):
    user = get_user(app, "E1001")
    hits = search(app, EMBEDDER, "salary bands reorganisation expenses", user, k=50,
                  mode=mode)
    assert {h.access for h in hits} <= {"everyone"}


def test_tools_work_through_the_app_role(app):
    alex, daniel = get_user(app, "E1001"), get_user(app, "E1005")
    assert run_tool(app, alex, "get_pto_balance", {"employee": "me"}).source
    r = run_tool(app, daniel, "get_salary", {"employee": "Priya Shah"})
    assert "£83,951" in r.content[0]["content"][0]["text"]
    holidays = run_tool(app, alex, "get_holidays", {"year": 2027})
    assert holidays.source and "9 holiday(s)" in holidays.content[0]["content"][-1]["text"]
