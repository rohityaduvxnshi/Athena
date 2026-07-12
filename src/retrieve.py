"""Retrieval — all local (BGE-M3 + BGE-reranker + Chroma), no LLM/API calls.

  dense()  — Phase 1: BGE-M3 dense query -> Chroma cosine top-k.
  hybrid() — Phase 3: dense ranking + BGE-M3 sparse (lexical) ranking, fused by RRF.
  rerank() — Phase 4: BGE-reranker-v2-m3 cross-encoder over the hybrid candidate pool.

Run from repo root:  python -m src.retrieve --mode dense|hybrid|rerank "your query"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chromadb  # noqa: E402

from src.config import (  # noqa: E402
    CANDIDATE_K,
    CHROMA_COLLECTION,
    CHROMA_DIR,
    DENSE_TOP_K,
    EMBED_MAX_LENGTH,
    EMBED_MODEL,
    RERANK_MAX_LENGTH,
    RERANK_TOP_K,
    RERANKER_MODEL,
    SPARSE_WEIGHTS_PATH,
)

_model = None
_reranker_tok = None
_reranker_model = None
_coll = None
_sparse: dict[str, dict[str, float]] | None = None  # chunk_id -> {token_str: weight}


def _get_model():
    global _model
    if _model is None:
        from FlagEmbedding import BGEM3FlagModel  # lazy import (pulls torch)

        _model = BGEM3FlagModel(EMBED_MODEL, use_fp16=False)
    return _model


def _get_reranker():
    """bge-reranker-v2-m3 via transformers directly.

    FlagEmbedding 1.4.0's FlagReranker breaks on transformers 5.x
    (XLMRobertaTokenizer.prepare_for_model removed), so we run the cross-encoder
    ourselves: tokenize (query, passage) pairs -> logits -> sigmoid.
    """
    global _reranker_tok, _reranker_model
    if _reranker_model is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        _reranker_tok = AutoTokenizer.from_pretrained(RERANKER_MODEL)
        _reranker_model = AutoModelForSequenceClassification.from_pretrained(RERANKER_MODEL)
        _reranker_model.eval()
    return _reranker_tok, _reranker_model


def _get_collection():
    global _coll
    if _coll is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _coll = client.get_collection(CHROMA_COLLECTION)
    return _coll


def _load_sparse() -> dict[str, dict[str, float]]:
    global _sparse
    if _sparse is None:
        _sparse = {}
        with SPARSE_WEIGHTS_PATH.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                _sparse[row["chunk_id"]] = row["lexical_weights"]
    return _sparse


def embed_query(query: str, sparse: bool = False):
    """Return (dense_vec, sparse_weights|None). sparse_weights keys are str token ids."""
    out = _get_model().encode(
        [query],
        max_length=EMBED_MAX_LENGTH,
        return_dense=True,
        return_sparse=sparse,
        return_colbert_vecs=False,
    )
    dense_vec = out["dense_vecs"][0].tolist()
    sparse_w = None
    if sparse:
        sparse_w = {str(k): float(v) for k, v in out["lexical_weights"][0].items()}
    return dense_vec, sparse_w


def _fetch(ids: list[str]) -> dict[str, dict]:
    """chunk_id -> {text, metadata} via Chroma get (for ids not already in hand)."""
    if not ids:
        return {}
    res = _get_collection().get(ids=ids, include=["documents", "metadatas"])
    return {
        cid: {"text": doc, "metadata": meta}
        for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"])
    }


def _rrf(rank_lists: list[list[str]], k: int = 60):
    """Reciprocal Rank Fusion. Returns (ordered_ids, scores)."""
    scores: dict[str, float] = {}
    for ranking in rank_lists:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores, key=lambda c: scores[c], reverse=True)
    return ordered, scores


def dense(query: str, k: int = DENSE_TOP_K) -> list[dict]:
    """Top-k passages by dense cosine similarity."""
    q_dense, _ = embed_query(query)
    res = _get_collection().query(
        query_embeddings=[q_dense],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"chunk_id": cid, "text": doc, "metadata": meta, "score": 1.0 - dist}
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def hybrid(query: str, k: int = DENSE_TOP_K, candidate_k: int = CANDIDATE_K) -> list[dict]:
    """Fuse dense + BGE-M3 sparse rankings via RRF; return top-k."""
    q_dense, q_sparse = embed_query(query, sparse=True)

    # Dense candidate ranking (Chroma).
    dres = _get_collection().query(
        query_embeddings=[q_dense],
        n_results=candidate_k,
        include=["documents", "metadatas"],
    )
    dense_ids = list(dres["ids"][0])
    cache = {
        cid: {"text": doc, "metadata": meta}
        for cid, doc, meta in zip(dres["ids"][0], dres["documents"][0], dres["metadatas"][0])
    }

    # Sparse candidate ranking: lexical dot-product over all stored chunk weights.
    sparse_w = _load_sparse()
    sparse_scores = {
        cid: sum(w * dw.get(tok, 0.0) for tok, w in q_sparse.items())
        for cid, dw in sparse_w.items()
    }
    sparse_ids = sorted(sparse_scores, key=lambda c: sparse_scores[c], reverse=True)[:candidate_k]

    fused_ids, rrf_scores = _rrf([dense_ids, sparse_ids])
    top = fused_ids[:k]
    cache.update(_fetch([c for c in top if c not in cache]))
    return [
        {"chunk_id": c, "text": cache[c]["text"], "metadata": cache[c]["metadata"],
         "score": rrf_scores[c]}
        for c in top
    ]


def rerank(query: str, k: int = RERANK_TOP_K, candidate_k: int = CANDIDATE_K) -> list[dict]:
    """Rerank the hybrid candidate pool with the BGE cross-encoder; return top-k."""
    import torch

    candidates = hybrid(query, k=candidate_k, candidate_k=candidate_k)
    if not candidates:
        return []
    tok, model = _get_reranker()
    pairs = [[query, c["text"]] for c in candidates]
    with torch.no_grad():
        inputs = tok(
            pairs, padding=True, truncation=True, return_tensors="pt", max_length=RERANK_MAX_LENGTH
        )
        logits = model(**inputs, return_dict=True).logits.view(-1).float()
        scores = torch.sigmoid(logits).tolist()
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    out = []
    for cand, score in ranked[:k]:
        cand = dict(cand)
        cand["score"] = float(score)
        out.append(cand)
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="dense", choices=["dense", "hybrid", "rerank"])
    ap.add_argument("query", nargs="*")
    args = ap.parse_args()

    q = " ".join(args.query) or "What are the principal risk factors?"
    fn = {"dense": dense, "hybrid": hybrid, "rerank": rerank}[args.mode]
    print(f"[{args.mode}] {q}\n")
    for h in fn(q):
        print(f"[{h['score']:.3f}] {h['chunk_id']}  ({h['metadata']['section'][:55]})")
        print("    " + h["text"][:160].replace("\n", " ") + "\n")
