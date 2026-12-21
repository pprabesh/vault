"""Rerank candidate chunks with a cross-encoder.

Embeddings compare a question and a chunk that were each turned into numbers separately. A
cross-encoder reads the question and one chunk together and scores how well that chunk answers
it, so it is slower but much more careful. We only run it on the top 20 or so candidates.

Default model: Xenova/ms-marco-MiniLM-L-6-v2 (80 MB), run locally through fastembed. Set
VAULT_RERANKER to try another, for example BAAI/bge-reranker-base (1 GB).
"""

from __future__ import annotations

import os
from functools import lru_cache

DEFAULT_RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=2)
def _model(name: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(name)


def reranker_name() -> str:
    return os.environ.get("VAULT_RERANKER", DEFAULT_RERANKER)


def rerank_scores(question: str, texts: list[str], model: str | None = None) -> list[float]:
    """A relevance score per text; higher is better. Scores are not probabilities."""
    if not texts:
        return []
    return [float(s) for s in _model(model or reranker_name()).rerank(question, texts)]
