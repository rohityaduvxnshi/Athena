"""Embed chunks with BGE-M3 (dense + sparse) and load them into Chroma.

One BGE-M3 pass yields both dense vectors (for Chroma) and sparse lexical
weights (persisted to JSONL for the Phase 3 hybrid retriever, so we never
re-embed). CPU only -> use_fp16=False.

Run from repo root:  python -m src.embed
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chromadb  # noqa: E402
from FlagEmbedding import BGEM3FlagModel  # noqa: E402

from src.config import (  # noqa: E402
    CHROMA_COLLECTION,
    CHROMA_DIR,
    EMBED_BATCH_SIZE,
    EMBED_MAX_LENGTH,
    EMBED_MODEL,
    SPARSE_WEIGHTS_PATH,
)
from src.ingest import build_chunks  # noqa: E402


def main() -> None:
    chunks = build_chunks()
    texts = [c["text"] for c in chunks]
    print(f"Embedding {len(chunks)} chunks with {EMBED_MODEL} on CPU "
          f"(max_length={EMBED_MAX_LENGTH}, batch={EMBED_BATCH_SIZE}) — this can take a while...")

    model = BGEM3FlagModel(EMBED_MODEL, use_fp16=False)  # CPU: fp16 must be False
    out = model.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        max_length=EMBED_MAX_LENGTH,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    dense = out["dense_vecs"]
    sparse = out["lexical_weights"]

    # Fresh Chroma collection (cosine; we supply our own normalized BGE-M3 vectors).
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(CHROMA_COLLECTION)
    except Exception:  # noqa: BLE001  (collection may not exist yet)
        pass
    coll = client.create_collection(CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})

    coll.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=[d.tolist() for d in dense],
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
    )

    # Persist sparse lexical weights (str keys for JSON round-trip; reload in Phase 3).
    with SPARSE_WEIGHTS_PATH.open("w", encoding="utf-8") as f:
        for c, weights in zip(chunks, sparse):
            row = {
                "chunk_id": c["chunk_id"],
                "lexical_weights": {str(k): float(v) for k, v in weights.items()},
            }
            f.write(json.dumps(row) + "\n")

    print(f"Added {coll.count()} vectors to Chroma collection "
          f"'{CHROMA_COLLECTION}' at {CHROMA_DIR}")
    print(f"Sparse weights -> {SPARSE_WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
