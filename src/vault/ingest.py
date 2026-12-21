"""Chunk the documents, embed the chunks and store them in Postgres.

Run with: make ingest   (after make db-up and make db-load)

The chunks table is rebuilt from scratch each time: with about a hundred chunks that takes
seconds, and it means a deleted document can never linger in search results.
"""

import psycopg
from pgvector.psycopg import register_vector

from vault.chunking import Chunk, chunk_all
from vault.config import DATABASE_URL
from vault.db import apply_rls
from vault.docs import load_all
from vault.embed import Embedder, get_embedder


def create_tables(conn: psycopg.Connection, dim: int) -> None:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute("DROP TABLE IF EXISTS chunks, index_meta")
    conn.execute(f"""
        CREATE TABLE chunks (
            chunk_id  text PRIMARY KEY,
            doc_id    text NOT NULL,
            title     text NOT NULL,
            section   text NOT NULL,
            access    text NOT NULL CHECK (access IN ('everyone', 'manager', 'hr')),
            office    text NOT NULL CHECK (office IN ('all', 'austin', 'london')),
            status    text NOT NULL CHECK (status IN ('current', 'superseded')),
            text      text NOT NULL,
            embedding vector({dim}) NOT NULL
        )""")
    conn.execute("CREATE INDEX chunks_access_idx ON chunks (access)")
    # Records which model made the vectors, so search can refuse to mix models.
    conn.execute("CREATE TABLE index_meta (model text NOT NULL, dim integer NOT NULL)")


def ingest(conn: psycopg.Connection, embedder: Embedder, chunks: list[Chunk]) -> int:
    register_vector(conn)
    create_tables(conn, embedder.dim)
    vectors = embedder.embed_documents([c.embed_text for c in chunks])
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (chunk_id, doc_id, title, section, access, office, status,"
            " text, embedding) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [(c.chunk_id, c.doc_id, c.title, c.section, c.access, c.office, c.status, c.text, v)
             for c, v in zip(chunks, vectors, strict=True)],
        )
    conn.execute("INSERT INTO index_meta VALUES (%s, %s)", (embedder.name, embedder.dim))
    apply_rls(conn)  # the table was rebuilt, so its policy is added again
    return len(chunks)


def main() -> None:
    embedder = get_embedder()
    chunks = chunk_all(load_all())
    with psycopg.connect(DATABASE_URL) as conn:
        n = ingest(conn, embedder, chunks)
    print(f"Stored {n} chunks from {len({c.doc_id for c in chunks})} documents "
          f"using {embedder.name} ({embedder.dim} dimensions).")


if __name__ == "__main__":
    main()
