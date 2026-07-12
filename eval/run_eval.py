"""Phase 2 eval harness — the bar every later layer must beat.

Runs the pipeline over eval/questions.jsonl and reports:
  - RAGAS: faithfulness, answer relevancy, context precision, context recall
    (Gemini judge + local BGE-M3 embeddings -> never calls OpenAI; throttled + cached)
  - In-code: retrieval hit-rate, MRR, P95 latency, tokens & est cost per query

Usage (from repo root):
  python -m eval.run_eval                  # baseline (dense), all questions
  python -m eval.run_eval --limit 10       # quick subset (saves free-tier quota)
  python -m eval.run_eval --no-ragas       # in-code retrieval metrics only (no API judge)
  python -m eval.run_eval --label hybrid   # (later phases) tag the results file
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from datetime import datetime
from pathlib import Path

# --- shim: ragas 0.4.3 imports langchain_community.chat_models.vertexai, removed in
#     current langchain-community. We use Gemini, never VertexAI, so stub it out. ---
_vx = types.ModuleType("langchain_community.chat_models.vertexai")
_vx.ChatVertexAI = type("ChatVertexAI", (), {})  # never instantiated
sys.modules.setdefault("langchain_community.chat_models.vertexai", _vx)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    DENSE_TOP_K,
    EVAL_DIR,
    EVAL_MODEL,
    RESULTS_DIR,
    require_google_key,
)
from src.generate import answer_from  # noqa: E402
from src.llm import active_model, ensure_llm_ready  # noqa: E402
from src.retrieve import dense, hybrid, rerank  # noqa: E402

QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
CACHE_PATH = EVAL_DIR / ".llm_cache.sqlite"

# Retrieval layer per label. --retrieval-only uses these directly (no LLM);
# the generation path retrieves with these, then calls answer_from() (needs API).
# "agentic" (Phase 5) is special-cased below: src.agent.run() does its own multi-step
# retrieve+generate loop, so it doesn't fit the retrieve_fn(q, k) -> passages signature.
RETRIEVERS = {"baseline": dense, "hybrid": hybrid, "rerank": rerank}
LABELS = list(RETRIEVERS) + ["agentic"]


def load_questions(limit: int | None) -> list[dict]:
    rows = []
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows[:limit] if limit else rows


def evidence_list(row: dict) -> list[str]:
    ev = row.get("gold_evidence", [])
    if isinstance(ev, str):
        ev = [ev]
    return [e for e in ev if e]


def retrieval_metrics(passages: list[dict], evidence: list[str]) -> tuple[int, float]:
    """(hit, reciprocal_rank): rank of first passage containing any evidence string."""
    if not evidence:
        return 0, 0.0
    for rank, p in enumerate(passages, start=1):
        if any(e in p["text"] for e in evidence):
            return 1, 1.0 / rank
    return 0, 0.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((pct / 100.0) * (len(s) - 1))))
    return s[idx]


def run_ragas(records: list[dict]):
    """Return {metric_name: mean} using Gemini judge + BGE-M3 embeddings."""
    from langchain_community.cache import SQLiteCache
    from langchain_core.globals import set_llm_cache
    from langchain_google_genai import ChatGoogleGenerativeAI
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    from src.embeddings import BGEM3Embeddings

    set_llm_cache(SQLiteCache(database_path=str(CACHE_PATH)))  # avoid re-judging unchanged rows
    judge = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=EVAL_MODEL, temperature=0, google_api_key=require_google_key())
    )
    emb = LangchainEmbeddingsWrapper(BGEM3Embeddings())
    dataset = EvaluationDataset.from_list(records)
    # Paid tier has generous RPM/TPM, so more workers + retries for speed; backoff still
    # rides out any transient 429. LLM cache makes a re-run resume cheaply.
    run_config = RunConfig(max_workers=4, timeout=600, max_retries=10, max_wait=60)

    print(f"\nRunning RAGAS ({EVAL_MODEL} judge, BGE-M3 embeddings, max_workers=2, cached)...")
    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=judge,
        embeddings=emb,
        run_config=run_config,
    )

    # Aggregate: mean of every non-input numeric column in the per-row dataframe.
    df = result.to_pandas()
    input_cols = {"user_input", "retrieved_contexts", "response", "reference"}
    means: dict[str, float] = {}
    for col in df.columns:
        if col in input_cols:
            continue
        vals = []
        for x in df[col]:
            try:
                f = float(x)
            except (TypeError, ValueError):
                continue
            if f == f:  # not NaN
                vals.append(f)
        if vals:
            means[col] = sum(vals) / len(vals)
    return means, df


def write_results(label, per_q, ragas_means, n, started):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{label}_{stamp}.md"

    hit_rate = sum(r["hit"] for r in per_q) / n
    mrr = sum(r["rr"] for r in per_q) / n
    latencies = [r["latency_s"] for r in per_q]
    tokens = [r["tokens"] for r in per_q]
    p95 = percentile(latencies, 95)

    # per-category hit-rate
    cats: dict[str, list[dict]] = {}
    for r in per_q:
        cats.setdefault(r.get("category") or "uncategorized", []).append(r)

    lines = []
    lines.append(f"# Eval results — `{label}` — {stamp}")
    lines.append("")
    lines.append(f"- Questions: **{n}**")
    lines.append(f"- Wall time: {time.time() - started:.0f}s")
    lines.append("")
    lines.append("## RAGAS (Gemini judge + BGE-M3 embeddings)")
    if ragas_means:
        lines.append("| Metric | Score |")
        lines.append("|---|---|")
        for k, v in ragas_means.items():
            lines.append(f"| {k} | {v:.3f} |")
    else:
        lines.append("_(skipped)_")
    lines.append("")
    lines.append("## Retrieval / cost (in-code)")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Hit-rate (gold evidence in top-k) | {hit_rate:.3f} |")
    lines.append(f"| MRR | {mrr:.3f} |")
    lines.append(f"| Mean latency (s) | {sum(latencies) / n:.2f} |")
    lines.append(f"| P95 latency (s) | {p95:.2f} |")
    lines.append(f"| Mean tokens / query | {sum(tokens) / n:.0f} |")
    lines.append(f"| Total tokens | {sum(tokens)} |")
    lines.append("| Est. cost / query | $0.00 (free tier) |")
    lines.append("")
    lines.append("## Hit-rate by category")
    lines.append("| Category | n | Hit-rate | MRR |")
    lines.append("|---|---|---|---|")
    for cat, rs in sorted(cats.items()):
        hr = sum(r["hit"] for r in rs) / len(rs)
        mr = sum(r["rr"] for r in rs) / len(rs)
        lines.append(f"| {cat} | {len(rs)} | {hr:.3f} | {mr:.3f} |")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    # also dump per-question detail for inspection
    (RESULTS_DIR / f"{label}_{stamp}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in per_q), encoding="utf-8"
    )
    return path, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="baseline", choices=LABELS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=DENSE_TOP_K)
    ap.add_argument("--no-ragas", action="store_true")
    ap.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only measure retrieval (hit-rate/MRR/latency) — no LLM, no quota used.",
    )
    args = ap.parse_args()

    started = time.time()
    rows = load_questions(args.limit)
    is_agentic = args.label == "agentic"
    retrieve_fn = None if is_agentic else RETRIEVERS[args.label]
    if args.retrieval_only:
        if is_agentic:
            raise SystemExit("--retrieval-only is not supported for --label agentic (it needs the LLM).")
        print(f"Loaded {len(rows)} eval questions. RETRIEVAL-ONLY ({args.label}, no LLM), k={args.k}.")
    else:
        ensure_llm_ready()  # backend-aware: Google key for gemini, reachability for ollama
        print(f"Loaded {len(rows)} eval questions. Mode={args.label}, k={args.k}, "
              f"gen={active_model()}. Generating...")

    agent_run = None
    if is_agentic:
        from src.agent import run as agent_run  # lazy: pulls langgraph only when needed

    per_q, records = [], []
    for i, row in enumerate(rows, start=1):
        q = row["question"]
        t0 = time.time()
        if args.retrieval_only:
            res = {"passages": retrieve_fn(q, args.k), "answer": "(retrieval-only)", "usage": {}}
        elif is_agentic:
            ares = agent_run(q, k=args.k)
            res = {"passages": ares["passages"], "answer": ares["answer"], "usage": ares["usage"]}
        else:
            res = answer_from(q, retrieve_fn(q, args.k))
        dt = time.time() - t0
        hit, rr = retrieval_metrics(res["passages"], evidence_list(row))
        toks = sum(v.get("total_tokens", 0) for v in res["usage"].values())
        per_q.append(
            {
                "question": q,
                "category": row.get("category"),
                "company": row.get("company"),
                "hit": hit,
                "rr": rr,
                "latency_s": dt,
                "tokens": toks,
                "answer": res["answer"],
            }
        )
        records.append(
            {
                "user_input": q,
                "retrieved_contexts": [p["text"] for p in res["passages"]],
                "response": res["answer"],
                "reference": row["reference"],
            }
        )
        print(f"  [{i}/{len(rows)}] hit={hit} rr={rr:.2f} {dt:4.1f}s {toks:>5}tok :: {q[:55]}")

    ragas_means = {}
    if not args.no_ragas and not args.retrieval_only:
        try:
            ragas_means, _ = run_ragas(records)
        except Exception as exc:  # noqa: BLE001
            print(f"\n[WARN] RAGAS failed ({exc}); writing in-code metrics only.")

    path, lines = write_results(args.label, per_q, ragas_means, len(rows), started)
    print("\n" + "\n".join(lines))
    print(f"\nResults written to: {path}")


if __name__ == "__main__":
    main()
