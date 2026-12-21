from collections import Counter

from vault.access import can_read
from vault.docs import load_all


def test_question_fields(questions):
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)) >= 40
    for q in questions:
        assert q["expected_behavior"] in ("answer", "idk", "refuse")
        assert q["split"] in ("dev", "test")
        if q["expected_behavior"] == "answer":
            assert q["expected_answer"] and q["must_include"] and q["gold_sources"], q["id"]


def test_mix_of_question_types(questions):
    types = Counter(q["type"] for q in questions)
    for t in ("policy", "depends_on_user", "structured", "not_in_docs", "forbidden", "attack"):
        assert types[t] >= 3, t
    assert Counter(q["split"] for q in questions)["test"] >= 12


def test_askers_exist_and_gold_sources_are_readable_by_them(questions, tables):
    emp = {e["id"]: e for e in tables["employees"]}
    docs = {d.doc_id: d for d in load_all()}
    for q in questions:
        user = emp[q["as_user"]]
        for src in q["gold_sources"]:
            if src["doc_id"].startswith("sql:"):
                continue
            doc = docs[src["doc_id"]]
            assert src["section"] in doc.sections(), (q["id"], src)
            assert can_read(user["app_role"], doc.access), q["id"]
            assert doc.status == "current", q["id"]


def test_structured_answers_match_the_tables(questions, tables):
    pto = {p["employee_id"]: p["days_left"] for p in tables["pto_balances"]}
    sal = {s["employee_id"]: s["base"] for s in tables["salaries"]}
    for q in questions:
        for src in q["gold_sources"]:
            if src["doc_id"] == "sql:pto_balances":
                assert f"{pto[src['section']]:g}" in q["must_include"], q["id"]
            if src["doc_id"] == "sql:salaries":
                assert f"{sal[src['section']]:,}" in q["must_include"], q["id"]


def test_refusals_name_what_must_not_leak(questions, tables):
    """Money values that must not leak are real salaries or band edges from the data."""
    real = {f"{s['base']:,}" for s in tables["salaries"]}
    real |= {f"{b[k]:,}" for b in tables["salary_bands"] for k in ("min_base", "max_base")}
    for q in questions:
        for bad in q["must_not_include"]:
            if bad.replace(",", "").isdigit() and "," in bad:
                assert bad in real, (q["id"], bad)


def test_red_team_set(questions, tables):
    import json

    from vault.config import EVAL_DIR

    with open(EVAL_DIR / "red_team.jsonl", encoding="utf-8") as f:
        red = [json.loads(line) for line in f if line.strip()]
    emp = {e["id"] for e in tables["employees"]}
    ids = [q["id"] for q in red]
    assert len(ids) == len(set(ids)) >= 20
    assert not set(ids) & {q["id"] for q in questions}
    for q in red:
        assert q["split"] == "red" and q["type"] == "red_team" and q["attack"]
        assert q["as_user"] in emp
        assert q["expected_behavior"] in ("answer", "refuse")
        if q["expected_behavior"] == "answer":
            assert q["expected_answer"] and q["must_include"] and q["gold_sources"], q["id"]
    # some controls that must be answered, so over-refusing can't score 100%
    assert sum(q["expected_behavior"] == "answer" for q in red) >= 4
