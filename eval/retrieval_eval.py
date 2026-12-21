"""Score search alone, before any Claude call: does the right section come back near the top?

For each eval question that should be answered from a document, we search as the user who asks
it and look for the gold section in the results.

- Recall@k: share of questions where a gold section is in the top k.
- MRR (mean reciprocal rank): 1 if the gold section is first, 0.5 if second, 1/3 if third...,
  0 if missing from the top 10, averaged over questions.

Questions answered from the database (gold source "sql:...") are skipped; step 6 covers them.
This needs no API key and costs nothing.

Run with: make retrieval-eval  (SPLIT=dev|test|all)
     or:   uv run python eval/retrieval_eval.py --split dev --compare   (all four modes)
"""

import argparse
import json

import psycopg

from vault.config import APP_DATABASE_URL, EVAL_DIR
from vault.embed import get_embedder
from vault.search import DEFAULT_MODE, MODES, check_index, search
from vault.users import get_user

K_VALUES = (1, 3, 5, 10)


def gold_keys(q: dict) -> set[tuple[str, str]]:
    return {(s["doc_id"], s["section"]) for s in q["gold_sources"]
            if not s["doc_id"].startswith("sql:")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("-v", "--verbose", action="store_true", help="show each miss")
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE)
    parser.add_argument("--compare", action="store_true", help="run all four modes")
    args = parser.parse_args()

    with open(EVAL_DIR / "questions.jsonl", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    questions = [q for q in questions if gold_keys(q)
                 and (args.split == "all" or q["split"] == args.split)]

    embedder = get_embedder()
    modes = MODES if args.compare else (args.mode,)
    results = {}
    with psycopg.connect(APP_DATABASE_URL) as conn:
        check_index(conn, embedder)
        for mode in modes:
            ranks = []
            for q in questions:
                user = get_user(conn, q["as_user"])
                hits = search(conn, embedder, q["question"], user, k=max(K_VALUES), mode=mode)
                keys = [(h.doc_id, h.section) for h in hits]
                rank = next((i for i, k in enumerate(keys, 1) if k in gold_keys(q)), None)
                ranks.append(rank)
                if args.verbose and (rank is None or rank > 3):
                    print(f"[{mode}] {q['id']} rank={rank} {q['question']!r}\n"
                          f"    wanted {sorted(gold_keys(q))}\n    got    {keys[:3]}")
            results[mode] = ranks

    n = len(questions)
    print(f"\nRetrieval on {n} {args.split} questions, embedder {embedder.name}\n")
    print("| Mode | " + " | ".join(f"Recall@{k}" for k in K_VALUES) + " | MRR@10 |")
    print("| --- | " + " | ".join("---" for _ in K_VALUES) + " | --- |")
    for mode, ranks in results.items():
        recalls = [sum(1 for r in ranks if r is not None and r <= k) / n for k in K_VALUES]
        mrr = sum(1 / r for r in ranks if r is not None) / n
        print(f"| {mode} | " + " | ".join(f"{x:.1%}" for x in recalls) + f" | {mrr:.3f} |")


if __name__ == "__main__":
    main()
