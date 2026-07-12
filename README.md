# Athena — Agentic RAG over SEC 10-K Filings

Grounded, cited question-answering over a hard corpus (SEC 10-K filings), built in measured layers:
**baseline dense RAG → hybrid retrieval → reranking → an agentic loop**. Every layer must beat the
previous one on a RAGAS eval set, or it doesn't ship. See [`PROJECT_SPEC.md`](PROJECT_SPEC.md) for the
full spec and [the build plan](.) for the per-phase approach.

> Status: **Phases 0–1 (baseline), 3 (hybrid — dropped), 4 (reranker — the win), 5 (agentic loop — built
> + demoed), 6 (UI — backend-aware, agentic mode + provenance trace)** done. Retrieval tables below are final (measured free). RAGAS *generation*
> metrics + the full agentic eval are pending an LLM-budget decision (free Gemini = 20 req/day/model).

## Stack (CPU-only, free-tier)

| Layer | Choice |
|---|---|
| Corpus | ~8 large-cap 10-Ks via `edgartools` (SEC EDGAR) |
| Chunking | `MarkdownHeaderTextSplitter` + char cap (table-aware) |
| Embeddings | **BGE-M3** (`FlagEmbedding`) — dense + sparse from one model, on CPU |
| Vector store | **Chroma** (persisted) |
| Reranker | **BGE-reranker-v2-m3** (Phase 4) |
| LLM generation | **Local `qwen2.5:7b-instruct` / `llama3:8b` via Ollama** (free, unlimited, CPU) **or** Gemini 2.5 Flash — switch with `LLM_BACKEND` |
| LLM eval judge | **Gemini 2.5 Flash-Lite** (RAGAS; authoritative) |
| Eval | **RAGAS 0.4.3** (faithfulness, answer relevancy, context precision/recall) + hit-rate/MRR/latency/cost |
| Agentic loop | **LangGraph** plan→retrieve→reason→critique→rewrite (Phase 5) |
| UI | **Streamlit** (Phase 6) |

## Setup

```bash
# 1. Python deps (Windows / Python 3.12 / CPU)
uv venv
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt

# 2. Secrets — copy and fill in
cp .env.example .env
#   SEC_IDENTITY    -> "Your Name your.email@example.com" (required by SEC)
#   LLM_BACKEND     -> "ollama" (free/local, default) or "gemini"
#   GOOGLE_API_KEY  -> only for LLM_BACKEND=gemini + the RAGAS judge (https://aistudio.google.com/apikey)

# 3. (LLM_BACKEND=ollama) install Ollama + pull a model — free, no API key, runs on CPU
#   https://ollama.com/download   then:
ollama pull qwen2.5:7b-instruct     # ~4.7 GB; or use the smaller/faster llama3:8b
```

## Run (baseline pipeline)

```bash
python -m src.download_corpus     # fetch 10-Ks -> data/corpus/
python -m src.ingest              # inspect chunking (counts + sample)
python -m src.embed               # BGE-M3 -> Chroma + sparse_weights.jsonl
python -m src.generate "What were Apple's total net sales in the latest fiscal year?"
```

## Results

Eval set: **53 grep-verified questions** (24 single-fact, 21 table/figure, 8 multi-hop) over the 8 filings.

**Retrieval metrics (free, no LLM — local BGE-M3 + Chroma):**

| Layer | Hit-rate@5 | MRR | single-fact | table/figure | multi-hop | Latency/query |
|---|---|---|---|---|---|---|
| Baseline (dense) | 0.755 | 0.577 | 0.792 | 0.714 | 0.750 | **0.9s** |
| Hybrid (dense+sparse RRF) | 0.736 | 0.574 | 0.792 | 0.667 | 0.750 | 1.0s |
| Reranker @512 (truncated) | 0.755 | 0.525 | 0.792 | 0.714 | 0.750 | 36s |
| **Reranker @1024 (full visibility)** | **0.830** | **0.632** | **0.875** | **0.810** | 0.750 | 63s |
| + Agentic (multi-hop) | _full eval deferred_ | | | | **demoed ✓** | 3–7 LLM calls/Q |

> **Per-layer findings (measured + root-caused, not eyeballed):**
> - **Hybrid did not beat dense** (–0.019 hit-rate). Equal-weight RRF let lexical noise dilute strong dense matches — dropped.
> - **Reranking is the win, but only once it can see the whole chunk.** At the default 512-token window it looked useless (no gain, 40× slower) — because chunks average 2460 chars and **42% of gold figures sit past 512 tokens**, so the cross-encoder scored them blind. Raising `max_length` to 1024 (our max chunk ≈ 750 tok) lifted hit-rate **0.755 → 0.830 (+7.5 pts)** and table/figure **0.714 → 0.810 (+9.6 pts)**.
> - **Cost/latency trade-off (reported honestly):** reranking costs ~63s/query on CPU (no GPU) vs 0.9s for dense. So dense is the interactive default in the UI; reranking is the accuracy-max config. (Headroom remaining: dense recall@20 = 0.906, so ~8 pts still sit in questions the candidate pool misses — a chunking-iteration target.)
> - **Agentic loop (Phase 5) targets the multi-hop weakness** — a 2-entity question ("Compare A vs B") can't be covered by one top-k pull, so the plan step **decomposes** it into one sub-query per entity and retrieval **round-robin-merges** the results. Demoed live on Gemini: **Amazon-vs-Alphabet flips a baseline *refusal* (0 Amazon chunks retrieved) into a correct, fully-cited comparison** (`$716,924M` vs `$402,836M`, exact `$314,088M` delta) in **1 iteration / 3 calls**. Honest limit: Alphabet-vs-Meta — decomposition fixes *entity coverage* (Meta chunks now retrieved) but Meta's specific revenue figure sits at pool **rank 15** (a table-retrieval-depth issue rerank@5 also misses), so the agent answers Alphabet and faithfully refuses Meta, retrying to the cap (3 iters / 7 calls). Root cause is the table/figure recall ceiling → the chunking lever, **not** entity coverage. Cost is honest: **3 calls/Q** clean, **7 calls/Q** worst-case (retry-to-cap). Full 53-Q agentic RAGAS eval deferred to when the daily quota lifts.

**RAGAS generation metrics** (faithfulness, answer relevancy, context precision/recall) require an LLM
judge. The free Gemini tier is **20 requests/day/model** — too low for a 53-question RAGAS run — so these
are pending an LLM-budget decision (see CLAUDE.md build log). The retrieval metrics above are the primary,
free bar for the hybrid/reranker layers.

## Honest notes / known limits

- **CPU-only**: BGE-M3 + reranker run on CPU; fine for a small corpus, slow at scale.
- **Free LLM, two ways**: `LLM_BACKEND=ollama` runs a local 7–8B model (`qwen2.5:7b-instruct`) — **no API
  key, no quota** — so generation, the agentic loop, and the UI are fully free. Cost is latency: CPU
  generation over big RAG contexts is slow (seconds–minutes/call), and a 7–8B model is weaker than a
  frontier API model. `LLM_BACKEND=gemini` is the fast path but capped at 20 req/day free. Keep the agent
  on **dense** retrieval when generating locally — dense + a 7B model already ≈ 13.5/15.7 GB RAM.
- **RAGAS judge stays authoritative**: generation metrics use a strong judge (Gemini), not the local model
  (a weak judge gives unreliable scores). The full RAGAS run is on hold pending the LLM-budget decision.
- Failure cases will be documented here as the eval surfaces them.
