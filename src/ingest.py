"""Load 10-K markdown and split into header-aware, size-capped chunks.

MarkdownHeaderTextSplitter keeps the filing's section hierarchy as metadata; a
secondary recursive char split caps chunk size so BGE-M3 doesn't truncate. This
is the spec's "chunking is real work" surface — iterate here later if eval shows
tables being split.

Run from repo root:  python -m src.ingest
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_text_splitters import (  # noqa: E402
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, CORPUS_DIR, MIN_CHUNK_CHARS  # noqa: E402

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def _section_label(meta: dict) -> str:
    parts = [meta.get(h) for _, h in HEADERS]
    return " > ".join(p for p in parts if p)


def build_chunks() -> list[dict]:
    """Return a list of {chunk_id, text, metadata} dicts for the whole corpus."""
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=False)
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    md_files = sorted(CORPUS_DIR.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(
            f"No .md files in {CORPUS_DIR}. Run: python -m src.download_corpus"
        )

    chunks: list[dict] = []
    for path in md_files:
        ticker = path.stem
        text = path.read_text(encoding="utf-8")
        sections = md_splitter.split_text(text)          # header-tagged Documents
        sized = char_splitter.split_documents(sections)  # cap size, preserve metadata
        kept = [d for d in sized if len(d.page_content.strip()) >= MIN_CHUNK_CHARS]
        for i, doc in enumerate(kept):
            chunks.append(
                {
                    "chunk_id": f"{ticker}-{i:04d}",
                    "text": doc.page_content,
                    "metadata": {
                        "company": ticker,
                        "source": path.name,
                        "section": _section_label(doc.metadata) or "(root)",
                        "chunk_index": i,
                    },
                }
            )
    return chunks


def main() -> None:
    chunks = build_chunks()
    per_company = Counter(c["metadata"]["company"] for c in chunks)
    lengths = [len(c["text"]) for c in chunks]

    print(f"Total chunks: {len(chunks)}")
    for company, n in sorted(per_company.items()):
        print(f"  {company}: {n}")
    print(
        f"Chunk chars — min {min(lengths)}, mean {sum(lengths) // len(lengths)}, "
        f"max {max(lengths)}"
    )

    sample = chunks[len(chunks) // 2]
    print("\n--- sample chunk ---")
    print(f"id: {sample['chunk_id']} | section: {sample['metadata']['section']}")
    print(sample["text"][:600])


if __name__ == "__main__":
    main()
