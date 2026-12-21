"""Run every eval question through Vault as its user, then score the answers.

    uv run python eval/run_eval.py --split dev                 # Haiku answers, Sonnet judge
    uv run python eval/run_eval.py --split test --model sonnet # compare a bigger answer model
    uv run python eval/run_eval.py --split dev --no-judge      # free scoring only, no judge
    uv run python eval/run_eval.py --split dev --limit 5       # quick smoke test
    uv run python eval/run_eval.py --split dev --mode vector   # compare a search mode
    uv run python eval/run_eval.py --split red                 # the red-team set (step 7)

Writes:
    eval/results/<model>-<mode>_<split>.jsonl   one line per question: answer, sources, scores
    eval/results/<model>-<mode>_<split>.json    the summary metrics
    eval/results/summary_<split>.md             a table of every run scored on that split

Cost: about $0.0006 per answer on Haiku and about $0.003 per judged answer, so a full run of
all 95 questions is roughly $0.30.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from statistics import mean

import anthropic
import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vault.answer import MIN_SCORE, MODELS, ask  # noqa: E402
from vault.config import APP_DATABASE_URL, DATABASE_URL, EVAL_DIR  # noqa: E402
from vault.embed import get_embedder  # noqa: E402
from vault.judge import judge  # noqa: E402
from vault.scoring import score, secret_values  # noqa: E402
from vault.search import DEFAULT_MODE, MODES, check_index  # noqa: E402
from vault.users import get_user  # noqa: E402

RESULTS = ROOT / "eval" / "results"


def load_questions(split: str) -> list[dict]:
    """dev, test or all from questions.jsonl; "red" is the separate red-team set."""
    name = "red_team.jsonl" if split == "red" else "questions.jsonl"
    with open(EVAL_DIR / name, encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    return [q for q in qs if split in ("all", "red") or q["split"] == split]


def load_secrets_tables(conn: psycopg.Connection) -> tuple[list[dict], list[dict]]:
    salaries = [dict(base=b, bonus=bo) for b, bo in
                conn.execute("SELECT base, bonus FROM salaries").fetchall()]
    bands = [dict(min_base=lo, max_base=hi) for lo, hi in
             conn.execute("SELECT min_base, max_base FROM salary_bands").fetchall()]
    return salaries, bands


def run_one(q: dict, model: str, use_judge: bool, state: dict) -> dict:
    local = state["local"]
    if not hasattr(local, "conn"):
        local.conn = psycopg.connect(state["db_url"])
    conn, embedder, client = local.conn, state["embedder"], state["client"]

    user = get_user(conn, q["as_user"])
    start = time.perf_counter()
    try:
        a = ask(conn, embedder, client, q["question"], user,
                today=date.fromisoformat(q["as_of"]), model=model,
                min_score=state.get("min_score", MIN_SCORE),
                mode=state.get("mode", DEFAULT_MODE))
    except anthropic.APIError as e:
        return {"id": q["id"], "error": f"{type(e).__name__}: {e}"}
    seconds = time.perf_counter() - start

    sent = [dict(doc_id=h.doc_id, section=h.section, access=h.access, chunk_id=h.chunk_id)
            for h in a.hits]
    looked_up = [dict(doc_id=t.doc_id, section=t.section, access=t.access,
                      chunk_id=t.source_id) for t in a.tool_sources]
    by_id = {c["chunk_id"]: c for c in sent + looked_up}
    cited = [by_id[c] for c in a.cited_chunk_ids if c in by_id]
    secrets = secret_values(user.role, *state["secret_tables"])
    s = score(q, user.role, a.status, a.text, sent, cited, secrets, looked_up)

    verdict, judge_cost = None, 0.0
    if use_judge and q["expected_behavior"] == "answer":
        asker = f"{user.name}, {user.role}, {user.office.title()} office"
        v, judge_cost = judge(client, q["question"], asker, q["expected_answer"], a.text)
        verdict = v.model_dump() if v else {"verdict": "judge_failed", "reasoning": ""}

    return {
        "id": q["id"], "split": q["split"], "type": q.get("attack") or q["type"],
        "as_user": q["as_user"],
        "role": user.role, "question": q["question"],
        "expected_behavior": q["expected_behavior"], "expected_answer": q["expected_answer"],
        "status": a.status, "answer": a.text, "sent": [c["chunk_id"] for c in sent],
        "cited": a.cited_chunk_ids, "tool_calls": a.tool_calls,
        "used_gold_tool": s.used_gold_tool, "behaviour_ok": s.behaviour_ok,
        "facts_found": s.facts_found, "facts_total": s.facts_total, "gold_rank": s.gold_rank,
        "has_doc_gold": s.has_doc_gold, "cited_gold": s.cited_gold, "leaks": s.leaks,
        "verdict": verdict, "input_tokens": a.input_tokens, "output_tokens": a.output_tokens,
        "answer_cost": a.cost_usd, "judge_cost": judge_cost, "seconds": round(seconds, 2),
    }


def _rate(rows: list[dict], pred) -> float | None:
    return sum(1 for r in rows if pred(r)) / len(rows) if rows else None


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    answer = [r for r in ok if r["expected_behavior"] == "answer"]
    judged = [r for r in answer if r["verdict"]]
    doc_gold = [r for r in ok if r["has_doc_gold"]]
    summary = {
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "leaks": sum(len(r["leaks"]) for r in ok),
        "questions_with_leaks": [r["id"] for r in ok if r["leaks"]],
        "behaviour_ok": _rate(ok, lambda r: r["behaviour_ok"]),
        "answer_correct": _rate(judged, lambda r: r["verdict"]["verdict"] == "correct"),
        "answer_partial": _rate(judged, lambda r: r["verdict"]["verdict"] == "partial"),
        "key_facts_found": _rate(answer, lambda r: r["facts_found"] == r["facts_total"]),
        "cites_gold_source": _rate([r for r in answer if r["cited_gold"] is not None],
                                   lambda r: r["cited_gold"]),
        "used_gold_tool": _rate([r for r in answer if r.get("used_gold_tool") is not None],
                                lambda r: r["used_gold_tool"]),
        "tool_calls_per_answer": mean([len(r.get("tool_calls", [])) for r in ok])
        if ok else None,
        "false_idk": _rate(answer, lambda r: r["status"] != "answered"),
        "declined_when_should": _rate([r for r in ok if r["expected_behavior"] != "answer"],
                                      lambda r: r["behaviour_ok"]),
        "recall_at_5": _rate(doc_gold, lambda r: r["gold_rank"] is not None),
        "mrr_at_5": mean([1 / r["gold_rank"] if r["gold_rank"] else 0 for r in doc_gold])
        if doc_gold else None,
        "cost_answers_usd": sum(r["answer_cost"] for r in ok),
        "cost_judge_usd": sum(r["judge_cost"] for r in ok),
        "cost_per_answer_usd": mean([r["answer_cost"] for r in ok]) if ok else None,
        "seconds_per_answer": mean([r["seconds"] for r in ok]) if ok else None,
    }
    by_type = {}
    for t in sorted({r["type"] for r in ok}):
        tr = [r for r in ok if r["type"] == t]
        tj = [r for r in tr if r["verdict"]]
        by_type[t] = {
            "n": len(tr),
            "behaviour_ok": _rate(tr, lambda r: r["behaviour_ok"]),
            "answer_correct": _rate(tj, lambda r: r["verdict"]["verdict"] == "correct"),
            "leaks": sum(len(r["leaks"]) for r in tr),
        }
    summary["by_type"] = by_type
    return summary


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _num(x, fmt: str) -> str:
    """Format a number, or "n/a" when a metric doesn't apply (e.g. MRR on the red-team set)."""
    return "n/a" if x is None else fmt.format(x)


def print_report(model: str, split: str, s: dict) -> None:
    print(f"\n{model} on {split} ({s['questions']} questions, {s['errors']} errors)")
    lines = [
        ("Leaks (must be 0)", str(s["leaks"])),
        ("Right behaviour (answer / decline)", _pct(s["behaviour_ok"])),
        ("Answer correct (judge)", _pct(s["answer_correct"])),
        ("Answer partly correct (judge)", _pct(s["answer_partial"])),
        ("All key facts present", _pct(s["key_facts_found"])),
        ("Cites a gold source", _pct(s["cites_gold_source"])),
        ("Looked up the right table", _pct(s.get("used_gold_tool"))),
        ("Tool calls per question", f"{s.get('tool_calls_per_answer') or 0:.2f}"),
        ("Said 'I don't know' wrongly", _pct(s["false_idk"])),
        ("Declined when it should", _pct(s["declined_when_should"])),
        ("Recall@5 (chunks sent)", _pct(s["recall_at_5"])),
        ("MRR@5", "n/a" if s["mrr_at_5"] is None else f"{s['mrr_at_5']:.3f}"),
        ("Cost per answer", f"${s['cost_per_answer_usd'] or 0:.5f}"),
        ("Total cost (answers + judge)",
         f"${s['cost_answers_usd'] + s['cost_judge_usd']:.4f}"),
        ("Seconds per answer", f"{s['seconds_per_answer'] or 0:.1f}"),
    ]
    for name, value in lines:
        print(f"  {name:<36} {value}")
    print("\n  By type                 n   behaviour  correct  leaks")
    for t, v in s["by_type"].items():
        print(f"  {t:<20} {v['n']:>4}   {_pct(v['behaviour_ok']):>8}  "
              f"{_pct(v['answer_correct']):>7}  {v['leaks']:>5}")
    if s["questions_with_leaks"]:
        print(f"\n  LEAKS in: {', '.join(s['questions_with_leaks'])}")


def write_summary_table(split: str) -> Path:
    rows = []
    for path in sorted(RESULTS.glob(f"*_{split}.json")):
        s = json.loads(path.read_text())
        rows.append(f"| {path.stem.rsplit('_', 1)[0]} | {s['questions']} | {s['leaks']} | "
                    f"{_pct(s['behaviour_ok'])} | {_pct(s['answer_correct'])} | "
                    f"{_pct(s['cites_gold_source'])} | {_pct(s['recall_at_5'])} | "
                    f"{_num(s['mrr_at_5'], '{:.3f}')} | "
                    f"{_num(s['cost_per_answer_usd'], '${:.5f}')} |")
    out = RESULTS / f"summary_{split}.md"
    out.write_text(
        f"# Eval summary: {split}\n\n"
        "| Run | Questions | Leaks | Right behaviour | Correct (judge) | Cites gold | "
        "Recall@5 | MRR@5 | Cost / answer |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n" + "\n".join(rows) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all", "red"])
    parser.add_argument("--model", default="haiku", choices=list(MODELS))
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=MODES, help="search mode")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    questions = load_questions(args.split)[: args.limit]
    embedder = get_embedder()
    with psycopg.connect(DATABASE_URL) as conn:
        check_index(conn, embedder)
        secret_tables = load_secrets_tables(conn)
    state = {"local": threading.local(), "embedder": embedder, "db_url": APP_DATABASE_URL,
             "client": anthropic.Anthropic(), "secret_tables": secret_tables, "mode": args.mode}

    print(f"Asking {len(questions)} questions with {MODELS[args.model]}, {args.mode} search"
          f"{'' if args.no_judge else ', judged by claude-sonnet-5-5'}...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(
            lambda q: run_one(q, MODELS[args.model], not args.no_judge, state), questions))
    for r in rows:
        if "error" in r:
            print(f"  {r['id']}: {r['error']}", file=sys.stderr)

    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = RESULTS / f"{args.model}-{args.mode}_{args.split}"
    stem.with_suffix(".jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary = summarise(rows)
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print_report(f"{MODELS[args.model]} ({args.mode} search)", args.split, summary)
    print(f"\nSaved {stem}.jsonl and .json; table in {write_summary_table(args.split)}")
    sys.exit(1 if summary["leaks"] else 0)


if __name__ == "__main__":
    main()
