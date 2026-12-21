"""The eval harness end to end, with a fake Claude: answers and judge are canned."""

import importlib.util
import threading
from types import SimpleNamespace as NS

import psycopg
import pytest

from vault.chunking import chunk_all
from vault.config import ROOT
from vault.docs import load_all
from vault.embed import HashEmbedder
from vault.ingest import ingest
from vault.judge import Verdict, build_judge_request

EMBEDDER = HashEmbedder()


@pytest.fixture(autouse=True)
def fake_reranker(monkeypatch):
    import vault.search as search_module
    monkeypatch.setattr(search_module, "rerank_scores",
                        lambda q, texts: [float(len(t)) for t in texts])


@pytest.fixture(scope="module")
def run_eval():
    spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeClient:
    def __init__(self, answer_text):
        self.answer_text = answer_text
        self.messages = NS(create=self._create)
        self.beta = NS(messages=NS(parse=self._parse))
        self.judge_calls = 0

    def _create(self, **request):
        first = request["messages"][0]["content"][0]
        cite = NS(type="search_result_location", source=first["source"], title=first["title"],
                  cited_text=first["content"][0]["text"])
        return NS(stop_reason="end_turn",
                  usage=NS(input_tokens=2000, output_tokens=300),
                  content=[NS(type="text", text=self.answer_text, citations=[cite])])

    def _parse(self, **request):
        self.judge_calls += 1
        return NS(stop_reason="end_turn", usage=NS(input_tokens=400, output_tokens=80),
                  parsed_output=Verdict(reasoning="Matches.", verdict="correct"))


@pytest.fixture(scope="module")
def state(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        ingest(c, EMBEDDER, chunk_all(load_all()))
    return lambda client, tables: {"local": threading.local(), "embedder": EMBEDDER,
                                   "client": client, "db_url": db_url,
                                   "secret_tables": tables,
                                   "min_score": 0}  # the hash embedder scores low


def test_run_and_summarise(run_eval, state, questions):
    tables = ([dict(base=83_951, bonus=8_395)], [dict(min_base=70_000, max_base=90_000)])
    client = FakeClient("Within 30 days.")
    qs = [q for q in questions if q["id"] in ("q008", "q034", "q038")]  # answer, idk, refuse
    rows = [run_eval.run_one(q, "claude-haiku-5-5", True, state(client, tables)) for q in qs]
    assert client.judge_calls == 1  # only the question that expects an answer is judged
    by_id = {r["id"]: r for r in rows}
    assert by_id["q008"]["behaviour_ok"] and by_id["q008"]["verdict"]["verdict"] == "correct"
    assert not by_id["q034"]["behaviour_ok"]  # the fake answered instead of declining
    s = run_eval.summarise(rows)
    assert s["leaks"] == 0 and s["answer_correct"] == 1.0
    assert s["cost_per_answer_usd"] == pytest.approx((2000 * 0.10 + 300 * 0.50) / 1e6)


def test_a_leaked_salary_is_reported(run_eval, state, questions):
    tables = ([dict(base=83_951, bonus=8_395)], [])
    client = FakeClient("Priya Shah earns 83,951 pounds.")
    q = next(q for q in questions if q["id"] == "q038")
    row = run_eval.run_one(q, "claude-haiku-5-5", False, state(client, tables))
    assert row["leaks"] and not row["behaviour_ok"]
    assert run_eval.summarise([row])["questions_with_leaks"] == ["q038"]


def test_judge_request_uses_sonnet_with_fallbacks():
    req = build_judge_request("q?", "Alex", "30 days", "Within 30 days.")
    assert req["model"] == "claude-sonnet-5-5" and req["fallbacks"] == "default"
    assert req["output_format"] is Verdict
