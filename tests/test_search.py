"""Search against a real Postgres, with the HashEmbedder so no model download is needed."""

import psycopg
import pytest

from vault.access import ROLES, readable_levels
from vault.chunking import chunk_all
from vault.docs import load_all
from vault.embed import HashEmbedder
from vault.ingest import ingest
from vault.search import check_index, search
from vault.users import User, get_user

EMBEDDER = HashEmbedder()


@pytest.fixture(scope="module")
def conn(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        ingest(c, EMBEDDER, chunk_all(load_all()))
        yield c


def test_role_comes_from_the_database(conn):
    assert get_user(conn, "E1001").role == "employee"
    assert get_user(conn, "E1005").role == "hr"
    with pytest.raises(LookupError):
        get_user(conn, "E9999")


@pytest.mark.parametrize("role", ROLES)
def test_no_eval_question_returns_an_unreadable_chunk(conn, questions, role):
    """Ask every eval question as every role, and look far down the list (k=50)."""
    user = User(id="test", name="Test", role=role, office="austin", title="")
    allowed = set(readable_levels(role))
    for q in questions:
        hits = search(conn, EMBEDDER, q["question"], user, k=50)
        assert hits, q["id"]
        assert {h.access for h in hits} <= allowed, (role, q["id"])


def test_employee_sees_only_public_chunks_even_when_asking_for_everything(conn):
    user = get_user(conn, "E1001")
    hits = search(conn, EMBEDDER, "salary bands merit budget reorganisation calibration",
                  user, k=500)
    assert hits and {h.access for h in hits} == {"everyone"}
    hr_hits = search(conn, EMBEDDER, "salary bands", get_user(conn, "E1005"), k=3)
    assert hr_hits[0].doc_id == "hr-salary-bands"


def test_superseded_policies_only_on_request(conn):
    user = get_user(conn, "E1001")
    q = "remote work office attendance days a week"
    assert all(h.status == "current" for h in search(conn, EMBEDDER, q, user, k=200))
    old = search(conn, EMBEDDER, q, user, k=200, include_superseded=True)
    assert "policy-remote-work-2024" in {h.doc_id for h in old}


def test_index_built_with_another_model_is_rejected(conn):
    check_index(conn, EMBEDDER)
    with pytest.raises(RuntimeError, match="make ingest"):
        check_index(conn, HashEmbedder(dim=128))
