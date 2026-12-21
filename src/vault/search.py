"""Vector search, filtered by the user's role inside the SQL query.

The WHERE clause is the security boundary: a chunk the user may not read is never selected,
so it can't reach Claude, a log line or the screen. Superseded policies are left out unless
asked for, so an old rule can't outrank the current one.

Try it:  uv run python -m vault.search "Is Dec 26 a holiday?" --as E1002
"""

import argparse
from dataclasses import dataclass

import psycopg
from pgvector.psycopg import register_vector

from vault.access import readable_levels
from vault.config import DATABASE_URL
from vault.embed import Embedder, get_embedder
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
    score: float  # cosine similarity, 1.0 = same direction


def check_index(conn: psycopg.Connection, embedder: Embedder) -> None:
    row = conn.execute("SELECT model, dim FROM index_meta").fetchone()
    if row is None or row[0] != embedder.name:
        raise RuntimeError(
            f"The index was built with {row and row[0]!r} but search uses {embedder.name!r}. "
            "Run `make ingest` again."
        )


def search(conn: psycopg.Connection, embedder: Embedder, question: str, user: User,
           k: int = 5, include_superseded: bool = False) -> list[Hit]:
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
    return [Hit(*r[:8], score=float(r[8])) for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Vault's documents as a given user.")
    parser.add_argument("question")
    parser.add_argument("--as", dest="user", default="E1001", help="employee id, e.g. E1002")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    embedder = get_embedder()
    with psycopg.connect(DATABASE_URL) as conn:
        check_index(conn, embedder)
        user = get_user(conn, args.user)
        hits = search(conn, embedder, args.question, user, k=args.k)
    print(f"As {user.name} ({user.role}, {user.office}): {args.question}\n")
    for i, h in enumerate(hits, 1):
        preview = " ".join(h.text.split())[:110]
        print(f"{i}. {h.score:.3f}  {h.title} > {h.section}  [{h.access}]")
        print(f"   {preview}...")


if __name__ == "__main__":
    main()
