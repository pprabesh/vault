"""Turn text into vectors (embeddings).

The default model is BAAI/bge-small-en-v1.5, run locally through fastembed (ONNX, no GPU or
PyTorch needed). It returns 384 numbers per text. The first run downloads about 130 MB from
Hugging Face.

`HashEmbedder` is a tiny stand-in used by the tests: it needs no download and is
deterministic, but it only matches shared words, so its search results are poor. Never use it
for eval numbers.
"""

import hashlib
import os
import re
from typing import Protocol

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL):
        from fastembed import TextEmbedding  # imported here so tests don't load ONNX

        self.name = model
        self._model = TextEmbedding(model)
        self.dim = len(self.embed_query("dimension check"))

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return list(self._model.embed(texts))

    def embed_query(self, text: str) -> np.ndarray:
        # bge models expect queries to carry an instruction prefix; query_embed adds it.
        return next(iter(self._model.query_embed(text)))


class HashEmbedder:
    """Bag of words hashed into a fixed-size vector. For tests only."""

    def __init__(self, dim: int = 384):
        self.name = f"hash-{dim}"
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def get_embedder(name: str | None = None) -> Embedder:
    """The embedder named by VAULT_EMBEDDER ("hash" or a fastembed model name)."""
    name = name or os.environ.get("VAULT_EMBEDDER", DEFAULT_MODEL)
    return HashEmbedder() if name.startswith("hash") else FastEmbedder(name)
