"""Search, filtered by the user's role inside the SQL query.

The WHERE clause is the security boundary: a chunk the user may not read is never selected,
so it can't reach Claude, a log line or the screen. Superseded policies are left out unless
asked for, so an old rule can't outrank the current one. BM25 builds its index from the same
filtered rows (see bm25.py).

Four modes, compared in eval/retrieval_eval.py:
- vector: embeddings only (step 2)
- bm25: keywords only
- hybrid: both lists merged with reciprocal rank fusion (RRF)
- rerank: hybrid, then the top candidates re-scored by a cross-encoder

Try it:  uv run python -m vault.search "Is Dec 26 a holiday?" --as E1002 --mode rerank
"""

import argparse
import os
from dataclasses import dataclass, replace

import psycopg
from pgvector.psycopg import register_vector

from vault.access import readable_levels
from vault.bm25 import bm25_search
from vault.config import APP_DATABASE_URL
from vault.db import set_user
from vault.embed import Embedder, get_embedder
from vault.rerank import rerank_scores
from vault.users import User, get_user


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    access: str
    office: str
    status: str
    text: str
    score: float  # the ranking score of the mode used (cosine, BM25, RRF or reranker)
    vector_score: float | None = None  # cosine similarity, when vector search found it


MODES = ("vector", "bm25", "hybrid", "rerank")
DEFAULT_MODE = os.environ.get("VAULT_SEARCH_MODE", "rerank")
RRF_K = 60  # the usual constant; it damps the gap between rank 1 and rank 2
CANDIDATES = 20  # how many results each method contributes before merging or reranking


def check_index(conn: psycopg.Connection, embedder: Embedder) -> None:
    row = conn.execute("SELECT model, dim FROM index_meta").fetchone()
    if row is None or row[0] != embedder.name:
        raise RuntimeError(
            f"The index was built with {row and row[0]!r} but search uses {embedder.name!r}. "
            "Run `make ingest` again."
        )


def vector_search(conn: psycopg.Connection, embedder: Embedder, question: str, user: User,
                  k: int, include_superseded: bool = False) -> list[Hit]:
    register_vector(conn)
    q = embedder.embed_query(question)
    rows = conn.execute(
        """
        SELECT chunk_id, doc_id, title, section, access, office, status, text,
               1 - (embedding <=> %(q)s) AS score
        FROM chunks
        WHERE access = ANY(%(levels)s)
          AND (status = 'current' OR %(old)s)
        ORDER BY embedding <=> %(q)s
        LIMIT %(k)s
        """,
        {"q": q, "levels": readable_levels(user.role), "old": include_superseded, "k": k},
    ).fetchall()
    return [Hit(*r[:8], score=float(r[8]), vector_score=float(r[8])) for r in rows]


def keyword_search(conn: psycopg.Connection, question: str, user: User, k: int,
                   include_superseded: bool = False) -> list[Hit]:
    return [Hit(*row, score=score)
            for row, score in bm25_search(conn, question, user.role, k, include_superseded)]


def rrf(*ranked_lists: list[Hit]) -> list[Hit]:
    """Reciprocal rank fusion: each list gives a chunk 1 / (RRF_K + rank) points.

    Only ranks are used, so a cosine of 0.8 and a BM25 score of 12 never have to be compared.
    A chunk near the top of either list does well; near the top of both, better.
    """
    points: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for hits in ranked_lists:
        for rank, h in enumerate(hits, 1):
            points[h.chunk_id] = points.get(h.chunk_id, 0.0) + 1 / (RRF_K + rank)
            if h.vector_score is not None or h.chunk_id not in best:
                best[h.chunk_id] = h
    order = sorted(points, key=lambda c: -points[c])
    return [replace(best[c], score=points[c]) for c in order]


def search(conn: psycopg.Connection, embedder: Embedder, question: str, user: User,
           k: int = 5, include_superseded: bool = False, mode: str = DEFAULT_MODE,
           candidates: int = CANDIDATES) -> list[Hit]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    set_user(conn, user)  # row-level security filters for this user too (db/rls.sql)
    n = max(k, candidates)
    if mode == "vector":
        return vector_search(conn, embedder, question, user, k, include_superseded)
    if mode == "bm25":
        return keyword_search(conn, question, user, k, include_superseded)
    fused = rrf(vector_search(conn, embedder, question, user, n, include_superseded),
                keyword_search(conn, question, user, n, include_superseded))
    if mode == "hybrid":
        return fused[:k]
    pool = fused[:candidates]
    scores = rerank_scores(question, [f"{h.title} > {h.section}\n{h.text}" for h in pool])
    ranked = sorted(zip(pool, scores, strict=True), key=lambda p: -p[1])
    return [replace(h, score=s) for h, s in ranked[:k]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Vault's documents as a given user.")
    parser.add_argument("question")
    parser.add_argument("--as", dest="user", default="E1001", help="employee id, e.g. E1002")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE)
    args = parser.parse_args()

    embedder = get_embedder()
    with psycopg.connect(APP_DATABASE_URL) as conn:
        check_index(conn, embedder)
        user = get_user(conn, args.user)
        hits = search(conn, embedder, args.question, user, k=args.k, mode=args.mode)
    print(f"As {user.name} ({user.role}, {user.office}), {args.mode}: {args.question}\n")
    for i, h in enumerate(hits, 1):
        preview = " ".join(h.text.split())[:110]
        print(f"{i}. {h.score:.3f}  {h.title} > {h.section}  [{h.access}]")
        print(f"   {preview}...")


if __name__ == "__main__":
    main()
