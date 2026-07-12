# Athena — Agentic RAG, v1 Build Spec

Source of truth for this project. Build in phases. Run and verify each phase before starting the next. Do not generate all phases at once. Build the eval harness early — every change after baseline must be measured, not eyeballed.

## Objective
Answer complex questions over a hard, domain-specific corpus with grounded, cited answers. Prove quality with an evaluation harness, then show that hybrid retrieval, reranking, and an agentic loop each improve the measured numbers. Deploy a chat UI.

## Corpus (DECIDE FIRST)
Default: **SEC 10-K filings** (recognized hard benchmark: tables, long docs, precise figures). Impact story: competitive-intelligence Q&A over filings. This is document-QA, not trading.
Swap options (one-line change): large open-source framework docs + source; legal/regulatory text (GDPR, contracts).
Rule: pick the domain you can defend in an interview.

## v1 Scope (LOCKED) — baseline before agentic
Build order is the point. Each layer must beat the previous on the eval set or it doesn't ship.
1. Baseline RAG: ingest → chunk → embed → dense retrieve → generate with inline citations.
2. Eval harness (build right after step 1 retrieval works).
3. Hybrid retrieval (dense + sparse).
4. Reranker over top-k candidates.
5. Agentic loop (plan → retrieve → reason → critique → rewrite), with an iteration cap.
6. Deployed chat UI.

### Out of scope for v1 (defer to v2)
Multi-agent graphs, GraphRAG, fine-tuning, multi-corpus. Do not add these.

## Stack
- Embedding + reranker: BGE-M3 + BGE-reranker-v2 (open, MIT, self-hostable; BGE-M3 gives dense + sparse in one model → hybrid without a separate keyword index). Zero-ops alt: OpenAI text-embedding-3-large. No GPU: nomic-embed-text.
- Vector DB: FAISS or Chroma to start; Milvus only if demonstrating scale.
- Orchestration: LangGraph (agentic loop) or LlamaIndex.
- Eval/observability: RAGAS + LangSmith.
- Serving/UI: FastAPI + Streamlit.

## Guardrails (enforce — non-negotiable)
1. **Measure, don't eyeball.** No claim ("reranking helped", "agentic helped") without an eval-set number before and after.
2. **Grounded citations.** Every answer cites the retrieved passage(s) it used. Measure faithfulness (is the answer supported by retrieved context).
3. **Chunking is real work.** Tables and long docs break naive fixed-size chunking. Iterate here; it's where retrieval quality lives.
4. **Cap agent cost.** Hard iteration limit on the agentic loop. Track tokens and cost per query from the start.
5. **Start small.** 10–50 docs first for fast iteration; scale the corpus only once the pipeline runs end to end.

## Eval Set (build in Phase 2, reuse everywhere)
- 50–100 questions with known correct answers drawn from the corpus.
- Mix: single-fact lookups, table/figure extraction, and multi-hop questions spanning sections/documents.
- Metrics: faithfulness, context precision, context recall, answer relevancy. Also track retrieval hit-rate / MRR, P95 latency, cost/query.
- This harness also chooses the embedding model — run candidates through it, don't trust the leaderboard alone.

## Repo Structure
```
athena/
  data/
    corpus/         # source docs
    chroma/         # or faiss index
  eval/
    questions.jsonl # eval set
    run_eval.py     # RAGAS metrics
  src/
    ingest.py       # load + chunk
    embed.py        # BGE-M3 embeddings -> vector store
    retrieve.py     # dense, then hybrid, then + reranker
    generate.py     # answer + inline citations
    agent.py        # LangGraph plan/retrieve/critique/rewrite loop
  app/
    chat.py         # Streamlit UI
  requirements.txt
  README.md
  PROJECT_SPEC.md
```

## Build Phases (each = one Claude Code task, run + verify before next)

**Phase 1 — Baseline RAG.**
Ingest + chunk corpus, embed with BGE-M3 into Chroma/FAISS, dense retrieval, generate answers with inline citations. Verify: ask 5 questions by hand; confirm answers cite real retrieved passages, not invented ones.

**Phase 2 — Eval harness.**
Write the eval set (start with ~30 questions, grow to 50–100). Wire RAGAS. Record baseline faithfulness / context precision / recall / answer relevancy + hit-rate, latency, cost. This is the bar everything else must beat.

**Phase 3 — Hybrid retrieval.**
Add sparse retrieval (BGE-M3 supports it) alongside dense; fuse results. Re-run eval. Keep only if numbers improve; record the delta.

**Phase 4 — Reranker.**
Add BGE-reranker-v2 over the top-k candidates before generation. Re-run eval. Record the delta.

**Phase 5 — Agentic loop.**
LangGraph: plan → retrieve → reason → critique → (rewrite query and retry) with a hard iteration cap. Re-run eval. Record the delta AND the cost/latency increase — report both honestly.

**Phase 6 — Chat UI.**
Streamlit chat that shows answers with expandable citations. Surface which retrieved passages backed each answer.

**Phase 7 (optional, for "deployed" credibility).**
Dockerfile, deploy to Hugging Face Spaces or a small VM. Only after Phase 6 runs locally.

## Definition of Done (v1)
- End-to-end pipeline from local corpus to cited answers.
- Eval table showing metrics at each layer: baseline → hybrid → reranker → agentic, with deltas.
- Deployed chat UI with a live link.
- README states results honestly: which layers helped, by how much, where the system still fails (failure-case section), and the cost/latency of the agentic loop vs. baseline.

## Resume Metric to Capture
"Built an agentic RAG system over [corpus] with hybrid retrieval + reranking; on a RAGAS eval set of N questions, achieved faithfulness X and context-precision Y; documented per-layer gains and the cost/latency trade-off of the agentic loop (deployed: <link>)."
Fill X, Y, N with real numbers. A documented layer that *didn't* help is a credibility signal, not a failure.
