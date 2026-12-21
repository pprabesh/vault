"""Search against a real Postgres, with the HashEmbedder so no model download is needed."""

import psycopg
import pytest

import vault.search as search_module
from vault.access import ROLES, readable_levels
from vault.chunking import chunk_all
from vault.docs import load_all
from vault.embed import HashEmbedder
from vault.ingest import ingest
from vault.search import Hit, check_index, keyword_search, rrf, search
from vault.users import User, get_user

EMBEDDER = HashEmbedder()


@pytest.fixture(autouse=True)
def fake_reranker(monkeypatch):
    """Rerank by text length, so tests need no model download; real scores are in the eval."""
    monkeypatch.setattr(search_module, "rerank_scores",
                        lambda q, texts: [float(len(t)) for t in texts])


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


@pytest.mark.parametrize("mode", search_module.MODES)
@pytest.mark.parametrize("role", ROLES)
def test_no_eval_question_returns_an_unreadable_chunk(conn, questions, role, mode):
    """Ask every eval question as every role in every mode, far down the list (k=50)."""
    user = User(id="test", name="Test", role=role, office="austin", title="")
    allowed = set(readable_levels(role))
    for q in questions:
        hits = search(conn, EMBEDDER, q["question"], user, k=50, mode=mode)
        assert {h.access for h in hits} <= allowed, (role, mode, q["id"])


def test_employee_sees_only_public_chunks_even_when_asking_for_everything(conn):
    user = get_user(conn, "E1001")
    hits = search(conn, EMBEDDER, "salary bands merit budget reorganisation calibration",
                  user, k=500, mode="vector")
    assert hits and {h.access for h in hits} == {"everyone"}
    hr_hits = search(conn, EMBEDDER, "salary bands", get_user(conn, "E1005"), k=3, mode="vector")
    assert hr_hits[0].doc_id == "hr-salary-bands"


def test_superseded_policies_only_on_request(conn):
    user = get_user(conn, "E1001")
    q = "remote work office attendance days a week"
    assert all(h.status == "current" for h in search(conn, EMBEDDER, q, user, k=200, mode="vector"))
    old = search(conn, EMBEDDER, q, user, k=200, include_superseded=True, mode="vector")
    assert "policy-remote-work-2024" in {h.doc_id for h in old}


def test_index_built_with_another_model_is_rejected(conn):
    check_index(conn, EMBEDDER)
    with pytest.raises(RuntimeError, match="make ingest"):
        check_index(conn, HashEmbedder(dim=128))


def test_bm25_finds_exact_terms_and_respects_roles(conn):
    hits = keyword_search(conn, "FIN-07 form", get_user(conn, "E1001"), k=3)
    assert hits[0].chunk_id == "policy-expenses#how-to-claim"
    employee = keyword_search(conn, "salary bands minimum maximum", get_user(conn, "E1001"), 50)
    assert all(h.access == "everyone" for h in employee)
    hr = keyword_search(conn, "salary bands minimum maximum", get_user(conn, "E1005"), 3)
    assert hr[0].doc_id == "hr-salary-bands"


def _hit(cid, vector_score=None):
    return Hit(cid, "d", "t", "s", "everyone", "all", "current", "x", 0.0, vector_score)


def test_rrf_rewards_agreement_and_keeps_vector_scores():
    fused = rrf([_hit("a", 0.9), _hit("b", 0.8)], [_hit("b"), _hit("c")])
    assert [h.chunk_id for h in fused] == ["b", "a", "c"]
    assert fused[0].vector_score == 0.8 and fused[2].vector_score is None


def test_rerank_reorders_the_hybrid_pool(conn):
    user = get_user(conn, "E1001")
    hits = search(conn, EMBEDDER, "expense claim receipts", user, k=5, mode="rerank")
    lengths = [len(f"{h.title} > {h.section}\n{h.text}") for h in hits]
    assert lengths == sorted(lengths, reverse=True)  # the fake reranker prefers long chunks
