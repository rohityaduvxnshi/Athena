"""Generate a grounded answer with inline [n] citations over retrieved passages.

The prompt forces the model to answer ONLY from the numbered context and to cite
each claim with the passage number, so citations map 1:1 to retrieved chunks.
Faithfulness of these answers is measured in Phase 2 (RAGAS).

Run from repo root:  python -m src.generate "your question"
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DENSE_TOP_K  # noqa: E402
from src.llm import complete  # noqa: E402
from src.retrieve import dense  # noqa: E402

SYSTEM = (
    "You are a financial-analysis assistant answering questions about SEC 10-K filings. "
    "Answer ONLY using the numbered context passages below. Cite every claim with the "
    "passage number(s) in square brackets, e.g. [1] or [2][3]. If the answer is not in the "
    'context, say exactly: "I don\'t have enough information in the retrieved passages to '
    'answer." Do not use outside knowledge. Be concise and quote figures exactly as written.'
)


def _format_context(passages: list[dict]) -> str:
    blocks = []
    for i, p in enumerate(passages, start=1):
        m = p["metadata"]
        blocks.append(f"[{i}] ({m['company']} 10-K — {m['section']})\n{p['text']}")
    return "\n\n".join(blocks)


def answer_from(question: str, passages: list[dict]) -> dict:
    """Generate a cited answer over already-retrieved passages (any retriever)."""
    context = _format_context(passages)
    prompt = (
        f"{SYSTEM}\n\n=== CONTEXT ===\n{context}\n\n"
        f"=== QUESTION ===\n{question}\n\n=== ANSWER ===\n"
    )
    result = complete(prompt)
    return {
        "question": question,
        "answer": result["text"],
        "passages": passages,
        "usage": result["usage"],
    }


def answer(question: str, k: int = DENSE_TOP_K) -> dict:
    """Return {question, answer, passages, usage}. passages[i] backs citation [i+1]."""
    return answer_from(question, dense(question, k))


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python -m src.generate "your question"')
        raise SystemExit(1)
    question = " ".join(sys.argv[1:])
    result = answer(question)

    print(f"Q: {result['question']}\n")
    print(result["answer"], "\n")
    print("--- citations ---")
    for i, p in enumerate(result["passages"], start=1):
        m = p["metadata"]
        print(
            f"[{i}] {m['company']} 10-K — {m['section'][:60]}  "
            f"(score {p['score']:.3f}, {p['chunk_id']})"
        )
    print("\nusage:", result["usage"])


if __name__ == "__main__":
    main()
