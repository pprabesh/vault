"""BM25 keyword search over the chunks a role may read.

BM25 scores a chunk by the question's words it contains, giving rare words (a form number,
"Boxing", "FIN-07") far more weight than common ones ("policy", "days"), and not rewarding a
long chunk just for being long. It is exact where embeddings are fuzzy, and fuzzy where they
are smart, which is why the two are combined.

There is one index per role, built from the same SQL filter as vector search, so keyword
search can never return a chunk the role may not read. With about a hundred chunks, building
an index takes milliseconds; indexes are cached until the chunks table is rebuilt.
"""

from __future__ import annotations

import threading

import bm25s
import psycopg
import Stemmer

from vault.access import Role, readable_levels

_stemmer = Stemmer.Stemmer("english")
_cache: dict[tuple[str, Role, bool], tuple[bm25s.BM25, list[tuple]]] = {}
_lock = threading.Lock()

COLUMNS = "chunk_id, doc_id, title, section, access, office, status, text"


def _tokenize(texts: list[str]):
    return bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer, show_progress=False)


def _index_version(conn: psycopg.Connection) -> str:
    """Changes whenever `make ingest` rebuilds the chunks table."""
    return str(conn.execute("SELECT 'chunks'::regclass::oid").fetchone()[0])


def _index(conn: psycopg.Connection, role: Role, include_superseded: bool):
    key = (_index_version(conn), role, include_superseded)
    with _lock:
        if key not in _cache:
            rows = conn.execute(
                f"SELECT {COLUMNS} FROM chunks WHERE access = ANY(%s) "
                "AND (status = 'current' OR %s) ORDER BY chunk_id",
                (readable_levels(role), include_superseded),
            ).fetchall()
            retriever = bm25s.BM25()
            # Title and heading are indexed with the text, as for embeddings.
            retriever.index(_tokenize([f"{r[2]} {r[3]}\n{r[7]}" for r in rows]),
                            show_progress=False)
            _cache[key] = (retriever, rows)
        return _cache[key]


def bm25_search(conn: psycopg.Connection, question: str, role: Role, k: int,
                include_superseded: bool = False) -> list[tuple[tuple, float]]:
    """(row, score) pairs, best first. Rows have the columns in COLUMNS."""
    retriever, rows = _index(conn, role, include_superseded)
    if not rows:
        return []
    ids, scores = retriever.retrieve(_tokenize([question]), k=min(k, len(rows)),
                                     show_progress=False)
    return [(rows[i], float(s)) for i, s in zip(ids[0], scores[0], strict=True) if s > 0]
