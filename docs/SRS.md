# Software Requirements Specification — Athena

**Version:** 0.1 · **Date:** 2026-06-29 · **Status:** Draft (living document)
**Related:** [`../PROJECT_SPEC.md`](../PROJECT_SPEC.md) (build spec), [`../CLAUDE.md`](../CLAUDE.md) (context & decisions)

---

## 1. Introduction

### 1.1 Purpose
Specify the requirements for **Athena**, an agentic Retrieval-Augmented Generation (RAG) system that
answers complex questions over SEC 10-K filings with **grounded, inline-cited** answers, and proves
answer quality with a measured evaluation harness.

### 1.2 Scope
Athena ingests a small corpus of 10-K filings, indexes them for semantic + keyword retrieval, and
generates cited answers. Retrieval quality is improved in measured layers — **dense → hybrid →
reranked → agentic** — each validated against a RAGAS eval set. The system runs locally on one
Windows/CPU machine and uses a free-tier LLM API for generation and evaluation. It ships with a chat
UI. It is **document-QA**, not financial advice or trading.

### 1.3 Definitions
| Term | Meaning |
|---|---|
| Chunk | A retrieval unit: a header-scoped, size-capped slice of a filing. |
| Dense retrieval | Semantic search over BGE-M3 embedding vectors (cosine). |
| Sparse retrieval | Lexical/keyword scoring via BGE-M3 lexical weights. |
| Hybrid | Dense + sparse candidates fused by Reciprocal Rank Fusion (RRF). |
| Rerank | Cross-encoder (BGE-reranker-v2-m3) re-scoring of top candidates. |
| Grounded / faithful | Every claim in an answer is supported by a retrieved passage. |
| Agentic loop | plan → retrieve → reason → critique → (rewrite & retry), capped. |
| RAGAS | LLM-as-judge eval framework (faithfulness, relevancy, context precision/recall). |

### 1.4 Stakeholders
- **End user** — asks natural-language questions, reads cited answers.
- **Developer/maintainer** — owns the corpus, pipeline, eval set, and per-layer decisions.
- **Reviewer (e.g. interviewer)** — inspects the honest per-layer results table.

---

## 2. Overall description

### 2.1 Product perspective
Self-contained local application. Vector store is embedded (Chroma, on-disk). The only external
dependency is a **free-tier LLM API** (Google Gemini) for generation and as the RAGAS judge.

### 2.2 Operating environment
Windows 11 · Python 3.12 · CPU-only · `uv`-managed venv · pip wheels only (no build toolchain).
See [`../CLAUDE.md`](../CLAUDE.md) §7 for pinned versions.

### 2.3 Constraints
- **C-1** CPU-only: all local models run without GPU (`use_fp16=False`).
- **C-2** Free-tier LLM: must respect Gemini rate limits (the eval-run bottleneck).
- **C-3** Disk: ~30 GB budget (models + venv + index).
- **C-4** Corpus starts small (8 filings, ~2.4k chunks); scale only after the pipeline is proven.
- **C-5** Reproducible: pinned deps; deterministic generation (`temperature=0`).

### 2.4 Assumptions & dependencies
- A valid `GOOGLE_API_KEY` (free) and a real `SEC_IDENTITY` ("Name email") are provided via `.env`.
- SEC EDGAR is reachable and the 10-K HTML is parseable by `edgartools`.
- BGE model weights are downloadable from Hugging Face once (then cached).

---

## 3. Functional requirements

### 3.1 Corpus & ingestion
- **FR-1** Download the latest 10-K for each configured ticker from SEC EDGAR, sending the required
  identity header; persist as markdown with a manifest. Re-runs are idempotent.
- **FR-2** Chunk each filing using header-aware splitting plus a size cap, attaching metadata
  `{company, source, section, chunk_index}`; drop empty/near-empty fragments.
- **FR-3** Chunking parameters (size, overlap, min length) are configurable in one place.

### 3.2 Embedding & indexing
- **FR-4** Embed every chunk with BGE-M3 in a single pass producing **dense and sparse** vectors.
- **FR-5** Store dense vectors + chunk text + metadata in a persisted Chroma collection (cosine).
- **FR-6** Persist sparse lexical weights per chunk to disk for later hybrid retrieval (no re-embed).

### 3.3 Retrieval (layered)
- **FR-7** *Dense* retrieval: return top-k chunks by cosine similarity to the query embedding.
- **FR-8** *Hybrid* retrieval (Phase 3): fuse dense + sparse rankings via RRF (k=60).
- **FR-9** *Rerank* (Phase 4): re-score the top-N hybrid candidates with the cross-encoder; keep top-k.
- **FR-10** Each retrieval mode returns passages with `{chunk_id, text, metadata, score}`.

### 3.4 Generation & citations
- **FR-11** Generate an answer **only** from the retrieved passages; refuse ("not enough information")
  when unsupported.
- **FR-12** Every claim carries an inline citation `[n]` mapping 1:1 to a retrieved passage.
- **FR-13** Return the backing passages alongside the answer for display/audit.

### 3.5 Agentic loop (Phase 5)
- **FR-14** Orchestrate plan → retrieve → reason → critique → (rewrite query & retry) via LangGraph.
- **FR-15** Enforce a **hard iteration cap** plus a recursion backstop; never loop unbounded.
- **FR-16** Record tokens and latency per query.

### 3.6 Evaluation (Phase 2, reused everywhere)
- **FR-17** Maintain an eval set (`questions.jsonl`, 30→100) mixing single-fact, table/figure, and
  multi-hop questions, each with a reference answer.
- **FR-18** Compute RAGAS faithfulness, answer relevancy, context precision, context recall — using
  Gemini as judge and BGE-M3 as embeddings (no OpenAI calls).
- **FR-19** Also compute retrieval hit-rate / MRR, P95 latency, and tokens & cost per query.
- **FR-20** Emit a results table per layer and record the **delta vs the previous layer**.

### 3.7 User interface (Phase 6)
- **FR-21** A chat UI that streams answers and shows **expandable citations** (which passage backed
  each `[n]`), with a baseline-vs-agentic toggle.

### 3.8 Deployment (Phase 7, optional)
- **FR-22** Containerize and deploy (e.g. Hugging Face Spaces) with a live link, after local Phase 6.

---

## 4. Non-functional requirements
- **NFR-1 Grounding:** measured faithfulness is the primary quality gate; unsupported claims are defects.
- **NFR-2 Measured progress:** no layer ships without a before/after eval number (spec guardrail #1).
- **NFR-3 Cost control:** token/cost tracked from day one; agentic loop is hard-capped (guardrail #4).
- **NFR-4 Portability:** installs and runs on a clean Windows 11 / Python 3.12 / CPU box via `uv`/pip.
- **NFR-5 Performance:** interactive single-query latency on CPU for the baseline; report P95.
- **NFR-6 Reproducibility:** pinned deps, `temperature=0`, persisted index, seeded eval set.
- **NFR-7 Observability:** per-query token usage and retrieved passages are inspectable.
- **NFR-8 Resilience:** respect SEC + Gemini rate limits (throttle, backoff, cache).

---

## 5. Evaluation metrics (targets filled in as phases land)
| Metric | Source | Baseline | Hybrid | +Rerank | +Agentic |
|---|---|---|---|---|---|
| Faithfulness | RAGAS | — | — | — | — |
| Answer relevancy | RAGAS | — | — | — | — |
| Context precision | RAGAS | — | — | — | — |
| Context recall | RAGAS | — | — | — | — |
| Retrieval hit-rate / MRR | in-code | — | — | — | — |
| P95 latency | in-code | — | — | — | — |
| Tokens / query | in-code | — | — | — | — |

---

## 6. External interfaces
- **Input:** ticker list (config) → SEC EDGAR; user question (text) → pipeline.
- **Output:** answer text + ordered backing passages + per-query usage; eval results tables.
- **LLM interface:** pluggable chat model (Gemini default; Groq swap is one line).

---

## 7. Acceptance criteria (Definition of Done, v1)
- **AC-1** End-to-end: local corpus → cited answer, runnable from documented commands.
- **AC-2** Phase 1 gate: 5 hand questions yield grounded answers whose `[n]` map to real passages.
- **AC-3** Eval table with deltas across baseline → hybrid → reranker → agentic.
- **AC-4** Deployed chat UI with a live link (Phase 7).
- **AC-5** README states honestly which layers helped, by how much, a **failure-case section**, and the
  agentic cost/latency vs baseline. A layer that didn't help is documented, not hidden.

---

## 8. Out of scope (v2)
Multi-agent graphs, GraphRAG, fine-tuning, multi-corpus. (Spec: do not add these in v1.)

## 9. Risks
| Risk | Mitigation |
|---|---|
| Free-tier rate limits stall eval | Flash-Lite, `max_workers≤3`, LLM cache, split runs across days. |
| CPU embedding slow / disk pressure | One-time embed; small corpus; relocatable HF cache. |
| Naive chunking splits financial tables | Header-aware + per-section chunking; iterate as eval reveals. |
| Library API drift (ragas/langchain) | Pinned versions; gotchas tracked in CLAUDE.md §6. |
