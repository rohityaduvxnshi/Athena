"""LangChain-compatible BGE-M3 embeddings adapter.

Reuses the singleton model from retrieve.py so RAGAS (answer-relevancy) shares one
model load and never falls back to OpenAI. A lock serializes encode() because RAGAS
may call embeddings from multiple worker threads and the model isn't thread-safe.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.embeddings import Embeddings  # noqa: E402

from src import retrieve  # noqa: E402
from src.config import EMBED_MAX_LENGTH  # noqa: E402

_encode_lock = threading.Lock()


class BGEM3Embeddings(Embeddings):
    """Dense BGE-M3 embeddings via the shared FlagEmbedding model."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with _encode_lock:
            out = retrieve._get_model().encode(
                texts,
                max_length=EMBED_MAX_LENGTH,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
        return [v.tolist() for v in out["dense_vecs"]]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
