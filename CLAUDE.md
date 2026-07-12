# CLAUDE.md — Athena project context

> Single source of truth for anyone (human or AI) working on this repo.
> **Keep the Build Log (§8) current — append a dated entry after every phase.**
> Spec: [`PROJECT_SPEC.md`](PROJECT_SPEC.md) · Requirements: [`docs/SRS.md`](docs/SRS.md)

## 0. ▶ RESUME HERE — current state & the one open decision (as of 2026-07-10)

**What's done (all measured FREE, no LLM calls):** Phases 0,1 ✅ · Phase 3 (hybrid) ✅ no-gain/dropped ·
Phase 4 (reranker) ✅ the win · **Phase 5 (agentic loop) ✅ built + adversarially reviewed + demoed on
real Gemini** · **Phase 6 UI ✅ complete** (backend-aware; agentic mode + provenance trace; generation live via Ollama). Eval set = **53 Qs, 53/53 verified**. Best
retrieval = **reranker @ max_length=1024: hit@5 0.830 / MRR 0.632** (dense baseline 0.755/0.577; hybrid
no gain). Formal PDF report: `docs/Athena_Project_Report.pdf`.

**✅ UNBLOCKED — generation now runs fully free/local via Ollama.** `src/llm.py` is backend-switchable
(`LLM_BACKEND=ollama|gemini`). **ollama** = local model (default `qwen2.5:7b-instruct`, `llama3:8b` also
pulled) over its REST API, **zero new deps, no daily quota** → generation + the agentic loop + the UI all
cost $0. `.env` now sets `LLM_BACKEND=ollama`. This removes the old hard blocker for everything except one
thing:

**🚧 The only remaining quota/quality question = the *authoritative* RAGAS judge.** A trustworthy 53-Q
RAGAS run wants a strong judge; free Gemini is 20 req/day and a local 7-8B judge gives only *indicative*
scores. **RAGAS is ON HOLD by decision — revisit after the local-generation work.** (Options when we
resume: local-judge indicative run now / small Gemini spot-check / paid or Groq for authoritative numbers.)
Retrieval metrics (the primary free bar) are already solid.

**❓ THE OPEN QUESTION (answer this to resume): which LLM provider/budget?**
- **A (recommended): enable pay-as-you-go on the existing Gemini key** (~$1 total for the whole project).
  Zero code change — `.env` already has `GOOGLE_API_KEY`; billing just lifts the 20/day cap.
- **B: free Groq key** — set `GROQ_API_KEY`, swap `src/llm.py` to `langchain-groq`
  (`llama-3.3-70b-versatile`). Higher request limit; token/day caps → reduced or multi-day eval.
- **C: Claude API** (~$15–100 by model) — swap `src/llm.py` to `langchain-anthropic`.
> User is sorting the key now (chose: build PDF report first, then fix API, then proceed). When `.env`
> billing/key is ready, **start at step 1 below.**

**▶ NEXT STEPS (in order):**
1. ✅ **DONE — LLM verified** live (`python -m src.llm` → "Athena online.", 36 tok).
2. **Finish Phase 2 — full RAGAS baseline** (needs the quota lift): `python -m eval.run_eval --label
   baseline` (Gemini judge=flash-lite + BGE-M3 embeddings; writes `eval/results/baseline_*.md`). Then
   `--label rerank` and `--label agentic`. Record faithfulness/relevancy/context P+R in §8 + README.
   ⚠️ Still needs ~300+ calls → do once billing/Groq lifts the 20/day cap (or spread across days w/ the
   SQLite LLM cache). A 3-Q smoke already validated the RAGAS path.
3. ✅ **DONE — Phase 5 agentic loop** (`src/agent.py`): LangGraph `StateGraph`
   plan→retrieve(decompose+merge)→reason→critique→(rewrite & retry); `iterations>=MAX_ITERS` (3) cap +
   derived `recursion_limit` backstop; tokens/latency/llm_calls tracked. Registered as `--label agentic`
   in `run_eval.py`. Demoed live on the multi-hop weakness — **clean win on Amazon-vs-Alphabet** (baseline
   refuses → agent answers correctly, 3 calls); honest partial on Alphabet-vs-Meta (decomposition fixes
   entity coverage but the Meta $200,966 figure sits at pool rank 15 → chunking-lever territory). See §8.
   > TODO when quota allows: full 53-Q `--label agentic` eval to quantify hit-rate/MRR/faithfulness gain
   > vs dense/rerank, especially on the 8 multi-hop Qs; report cost (3–7 calls/Q) + latency honestly.
4. ✅ **DONE — Phase 6 UI** (`app/chat.py` rewritten). Backend-aware (Ollama/Gemini via `src.llm`, no
   longer hardcoded Gemini); **agentic mode** wired to `src.agent.run` with a **provenance spine** rendering
   the plan→retrieve→reason→critique trace + tokens/iters/calls/latency; retrieval-only fallback when the
   model is offline; frontend-design visual pass. Verified: `AppTest` clean render + dense→generate smoke
   ($32,488M MSFT R&D, cited, free/local via Ollama). Live browser screenshot skipped (no Playwright).
5. **Phase 7 (NEXT)** — Dockerfile + deploy to Hugging Face Spaces; put the live link in README.
   (Note: Spaces is cloud, so generation there needs an API backend — set `LLM_BACKEND=gemini` + key in the
   Space secrets, since Ollama-on-CPU won't fit/behave in a free Space. Local dev stays on Ollama.)

**Optional API-free lever (can do anytime, ~90 min re-embed):** chunking iteration — smaller/table-aware
chunks into a SEPARATE Chroma collection to lift the recall ceiling (dense recall@20=0.906 vs hit@5
0.755) and weak table/figure MRR (0.48). Reversible; keep only if it beats reranker@1024's 0.830.

**Code state to know:** `retrieve.py` has `dense()/hybrid()/rerank()`; reranker uses **transformers**
(not FlagReranker — it breaks on transformers 5.x) with `RERANK_MAX_LENGTH=1024`. `generate.answer_from(q,
passages)` separates retrieval from the LLM call (any retriever). **`agent.py` has `run(question)` (the
Phase-5 loop) + `build_graph(llm_fn=…, retriever=…)` with both injectable so the whole graph is testable
with a fake LLM at $0 quota; agent knobs (`AGENT_MAX_ITERS/TOP_K/MAX_PASSAGES/RETRIEVER/RECURSION_LIMIT`)
live in `config.py`.** `run_eval.py` has `--retrieval-only` (free) and `--label baseline|hybrid|rerank|
agentic` (agentic is special-cased — it self-generates answer+passages). RAGAS needs the VertexAI import
shim (already in run_eval.py).

## 1. What Athena is
Agentic RAG over **SEC 10-K filings**: answer complex, competitive-intelligence questions
with **grounded, inline-cited** answers. Built in *measured* layers — each layer must beat the
previous one on a RAGAS eval set or it doesn't ship. Document-QA, **not** trading.

## 2. Hard environment constraints (this machine)
- **Windows 11**, **Python 3.12.10**, package manager **`uv`** (venv at `.venv/`).
- **CPU only** — no NVIDIA GPU (Intel Iris Xe, i5-1135G7, 15.7 GB RAM). All models run on CPU →
  `use_fp16=False` everywhere. RAM budget is tight: dense-agent + a 7-8B local LLM ≈ 13.5/15.7 GB, so keep
  the agent on **dense** retrieval when generating locally (rerank + LLM together risks OOM).
- **~19 GB free disk** (was ~30) — watch it; two BGE models (~4.6 GB) + venv (~3–4 GB) + Ollama models
  (llama3:8b + qwen2.5:7b ≈ 9.4 GB) live here.
- **LLM = free.** Two backends (switchable via `LLM_BACKEND`): **`ollama`** (local, unlimited, default now)
  or **`gemini`** (API, 20 req/day/model free cap). No paid APIs required.
- Shell: PowerShell. Run modules from repo root as `python -m src.<module>` (each script also
  has a `sys.path` shim so `python src/<module>.py` works too).

## 3. Approved stack & the decisions behind it
The plan was researched against **current (2026) library behavior**, not memory. Two of the spec's
default branch points flipped — recorded here so we don't regress:

| Concern | Decision | Why / gotcha |
|---|---|---|
| Corpus | 8 large-cap 10-Ks via **`edgartools`** | `.markdown()` keeps tables. SEC needs `set_identity("Name email")` or HTTP 403 (≤10 req/s). |
| Chunking | `MarkdownHeaderTextSplitter` + recursive char cap | Header hierarchy → metadata; `MIN_CHUNK_CHARS` drops empty fragments. **Chunking is the quality lever — iterate here.** |
| Embeddings | **BGE-M3** via `FlagEmbedding` (`BGEM3FlagModel`, `use_fp16=False`) | One `encode()` → **dense (1024-d) + sparse lexical_weights**. Dense → Chroma; sparse → `sparse_weights.jsonl` (reused in Phase 3, no re-embed). |
| Vector store | **Chroma**, persisted `data/chroma/`, cosine | Spec-named, clean Win/Py3.12 install. We pass our **own** BGE-M3 vectors (not Chroma's embedder). |
| Hybrid (Ph 3) | **In-code RRF** (k=60) over dense + BGE-M3 sparse | Explicit & explainable; sparse via `compute_lexical_matching_score`. **Rejected Qdrant** (a research agent pushed it) to honor the spec and keep fusion transparent. |
| Reranker (Ph 4) | **`FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=False)`** | Rerank top ~20 → keep ~5. ~1–5 s/20 pairs on CPU. |
| LLM gen (backend) | **`LLM_BACKEND=ollama`** → local `qwen2.5:7b-instruct` (or `llama3:8b`) via Ollama REST; **`=gemini`** → `gemini-2.5-flash` via `langchain-google-genai` | `src/llm.py` dispatches on the env; both return the same `{text, usage}` shape (Ollama path is stdlib-only, no dep). ollama = free/unlimited/CPU-slow; gemini = fast but 20/day. ⚠️ **Gemini 2.0 shut down 2026-06-01 — never use 2.0 IDs.** |
| LLM judge (RAGAS) | **Gemini `gemini-2.5-flash-lite`** (authoritative) — local judge only as *indicative* | judge quality matters more than gen quality; keep a strong judge. Needs `GOOGLE_API_KEY`. **RAGAS on hold.** |
| Eval | **`ragas==0.4.3`** | New API (see §6). Wrap Gemini as judge + **BGE-M3 as RAGAS embeddings** so it never calls OpenAI. `RunConfig(max_workers≤3)`. |
| Agentic loop (Ph 5) | **`langgraph` 1.2.x** | `StateGraph` + conditional edge loop-back; `iterations>=MAX_ITERS` hard cap + `recursion_limit` backstop. |
| Token/cost | `get_usage_metadata_callback()` | Track tokens from day one (free = $0, but track). |
| UI (Ph 6) | **Streamlit** | Expandable citations. |

**The real constraints to design around:** (a) free-tier **rate limits** are the eval bottleneck —
RAGAS does ~5–6 judge calls/question, so 100 q ≈ 500–700 calls; use Flash-Lite (~1000 req/day),
throttle, cache, split across days. (b) **disk**. (c) **CPU embedding time** (~minutes for the corpus).

## 4. Repo layout
```
data/corpus/   8 *.md filings + manifest.json + sparse_weights.jsonl   (gitignored)
data/chroma/   persisted Chroma dense index                            (gitignored)
eval/          questions.jsonl, run_eval.py, results/                  (Phase 2)
src/config.py        paths, model IDs, keys, chunk/retrieval knobs (edit settings HERE)
src/download_corpus.py  edgartools → data/corpus
src/ingest.py        load + chunk (table-aware)
src/embed.py         BGE-M3 dense+sparse → Chroma + sparse_weights.jsonl
src/retrieve.py      dense()  [+hybrid()/rerank() in Ph 3-4]
src/llm.py           Gemini client + token tracking
src/generate.py      answer + inline [n] citations
src/agent.py         LangGraph agentic loop  (Phase 5 ✅ — run()/build_graph(); injectable LLM+retriever)
app/chat.py          Streamlit UI            (Phase 6)
```

## 5. Commands
```bash
uv venv && uv pip install torch --index-url https://download.pytorch.org/whl/cpu && uv pip install -r requirements.txt
cp .env.example .env            # set GOOGLE_API_KEY + SEC_IDENTITY
python -m src.download_corpus   # fetch 10-Ks
python -m src.ingest            # chunk counts + sample (no model load)
python -m src.embed             # BGE-M3 → Chroma   (~20-30 min CPU, one-time)
python -m src.retrieve "risk factors"          # dense retrieval only (no API key)
python -m src.generate "Apple total net sales last fiscal year?"   # needs GOOGLE_API_KEY
```

## 6. Version-sensitive gotchas (don't copy old tutorials)
- **ragas 0.4.3**: `EvaluationDataset.from_list([...])` with columns
  `user_input` / `retrieved_contexts` / `response` / `reference` (NOT `ground_truths`). Metric classes:
  `Faithfulness`, `ResponseRelevancy`, `LLMContextPrecisionWithReference`, `LLMContextRecall`. Use the
  (deprecated-but-working) `evaluate()` path; pass `llm=` and `embeddings=` to avoid OpenAI.
- **Gemini**: only 2.5-tier IDs (`gemini-2.5-flash`, `gemini-2.5-flash-lite`). 2.0 is dead.
- **FlagEmbedding / FlagReranker on CPU**: `use_fp16=False` (fp16 is GPU-only).
- **BGE-M3 sparse keys**: persisted as strings in JSON; convert query weights to match in Phase 3.
- **SEC**: `SEC_IDENTITY` must be a real "Name email" or downloads 403.

## 7. Installed versions (2026-06-29, `.venv`)
python 3.12.10 · torch 2.12.1+cpu · **transformers 5.12.1** · sentence-transformers 5.6.0 ·
FlagEmbedding 1.4.0 · chromadb 1.5.9 · edgartools 5.40.0 · numpy 2.5.0 ·
langchain 1.3.11 · langchain-core 1.4.8 · langchain-text-splitters 1.1.2 ·
langchain-google-genai 4.2.6 · langchain-huggingface 1.2.2 · google-genai 2.10.0 ·
ragas 0.4.3 · langgraph 1.2.6 · rank-bm25 0.2.2
> Note: transformers **5.x** is newer than most FlagEmbedding tutorials assume — imports verified OK.
> Full freeze: `uv pip freeze`.

## 8. Build Log (newest first — APPEND after each phase)

### Phase 7 (deploy) — 2026-07-10 — 🚧 PREPARED + VERIFIED ($0); awaiting HF token to push
- **Decision: Architecture B — Hugging Face Spaces (native Streamlit SDK), NOT the VPS.** RAM gate on the
  Windows VPS (`athena.dash-board.in` box) = **8 GB total / 3.4 GB free** while already running the live
  portfolio → hosting Athena there (BGE-M3 ~2.5 GB, ~0.4 GB headroom) risks OOM-ing the portfolio. HF free
  `cpu-basic` = 2 vCPU / **16 GB** → BGE-M3 + Chroma + Gemini fit with ~11 GB headroom (RAM was only ever a
  worry with a co-resident Ollama model; on the Space the LLM is remote Gemini). Backend = **gemini** (Ollama
  can't run on the Space). Gemini **pay-as-you-go enabled** by user (verified live: `gemini-2.5-flash`,
  "Athena online.", 36 tok). Docker SDK deferred (only needed to bake BGE-M3 and kill the cold-start
  re-download; native works, just re-downloads the 2.3 GB model per cold start — `startup_duration_timeout: 1h`).
- **Recon first (5-agent workflow, verified vs live HF docs + the real repo, not memory):** the 6 runtime
  files are genuinely **Linux-portable** (zero backslash paths / drive letters / platform branches; pathlib
  throughout; `.env` degrades to Space env vars). Every real risk is **config/data**, not a portability bug.
  Blocker found + fixed: `data/` is gitignored → a fresh Space has no Chroma index → `get_collection` raises;
  fix = ship the prebuilt `data/chroma/` (67 MB) via `hf upload` (auto-LFS). Also caught: local
  `LLM_BACKEND=ollama` must NOT carry over (breaks generation vs dead `localhost:11434`); `.streamlit/config.toml`
  pins `port=8765` which breaks HF (needs 8501); `sparse_weights.jsonl` is 11 MB (>10 MB LFS threshold).
- **Cost guard (public paid LLM).** Added an **env-gated** guard at the Gemini **chokepoint** `src/llm.py::
  _gemini_complete()` (not chat.py) so BOTH the single-shot path AND the agent's 3–7 calls/question count
  once each: process-global **daily** counter (`ATHENA_DAILY_LLM_CAP`, module global in llm.py → survives
  Streamlit reruns, resets on date change) + per-session counter (`ATHENA_SESSION_LLM_CAP`, `st.session_state`,
  accessed defensively so CLI/eval/tests skip it). **Caps default 0 = disabled → `run_eval.py`'s 300+ calls
  are unaffected.** On breach raises `DemoLimitReached`; `app/chat.py` catches it and shows a friendly message
  **plus live dense passages** (retrieval stays up). Known ceiling: an agentic run started at cap-1 can
  overshoot ≤6 calls before one trips — fine for a demo. `ponytail:` 429-degrade branch skipped (billing on).
- **Files:** `src/config.py` (+2 cap vars), `src/llm.py` (guard + `DemoLimitReached` + `_selfcheck()`),
  `app/chat.py` (catch + message), `requirements.txt` (CPU-torch pin `torch==2.12.1+cpu` + `--extra-index-url`,
  pinned FlagEmbedding/transformers/chromadb/streamlit/langgraph/langchain-google-genai for a reproducible
  Linux build), **`deploy/hf/`** (README with Space YAML front-matter, port-less `config.toml`, `deploy.ps1`).
  torch `2.12.1+cpu` **linux cp312 manylinux_2_28_x86_64 wheel confirmed to exist**; langgraph confirmed
  1.2.6 (also transitive via langchain, pinned anyway since agent.py imports it directly).
- **Verified ($0):** cost-guard `_selfcheck` (daily cap enforced + disabled=no-op); guard **fires at the
  Gemini entrypoint BEFORE any API call** (proved with cap=1, no network); `py_compile` all edits; **AppTest**
  renders clean (1 selectbox/slider/toggle, no exception). No git commit (user hasn't asked).
- **🚧 BLOCKED on user (external creds/actions):** (1) HF account + **WRITE token** (`hf auth login`);
  (2) run `deploy/hf/deploy.ps1 <hf-username>`; (3) set Space Secret `GOOGLE_API_KEY` + Variables
  `LLM_BACKEND=gemini`, `AGENT_RETRIEVER=dense`, `ATHENA_DAILY_LLM_CAP`, `ATHENA_SESSION_LLM_CAP`; (4) Caddy
  redirect `athena.dash-board.in → <user>-athena.hf.space` on the VPS; (5) portfolio card → live. Optional
  keep-alive pinger (free Space sleeps at 48 h).

### Phase 6 (UI) — 2026-07-10 — ✅ COMPLETE (retrieval + free/local generation live; agentic mode + provenance trace)
- **Rewrote `app/chat.py`** (was a stale scaffold hardcoded to "Gemini" + gated on `GOOGLE_API_KEY`). Now
  **backend-aware**: generation readiness comes from `src.llm.ensure_llm_ready()`/`active_model()`, so the UI
  labels the real backend (default Ollama `qwen2.5:7b-instruct`) and **degrades to retrieval-only** (passages,
  no answer) if the model is offline instead of breaking. Four **answer modes**: Dense / Hybrid / Reranked
  (retrieve → single `generate.answer_from`) + **Agentic** (`src.agent.run` — the Phase-5 loop). Sidebar
  "Generate answer" toggle for fast retrieval-only iteration; RAM/latency caveats surfaced in copy (rerank+gen
  is memory-heavy; agentic = 3–7 local calls = minutes on CPU).
- **Signature UI = the "provenance spine"** — a left-margin audit trail rendering each trace step as a coloured
  node (ink=step, viridian=sufficient, amber=retry/empty) so the agentic loop is legible; **citations are
  first-class chips** linking to "exhibit" cards (retrieved passages, `:target`-highlighted on click), and a
  per-answer metrics stamp (latency · tokens · iters·calls for agentic · model). Design pass (frontend-design
  skill): "bond paper / banknote viridian" palette, Fraunces/Newsreader/IBM Plex Mono, native theme in
  **`.streamlit/config.toml`**. **No new deps** (fonts via Google Fonts @import; pure helpers stdlib-only in
  `app/ui_format.py`, HTML-escaped before injection).
- **Verified (all free/local):** `python app/ui_format.py` self-check (citation-linking + spine-state mapping);
  `streamlit.testing.v1.AppTest` runs the whole script with **no exception** (1 selectbox/1 slider/1 toggle);
  `turn_html` asserted on an agentic-shaped turn (citation links, bold, node colours, chunk-id stamp, conditional
  agentic metrics); server boots headless on :8765 (health 200, no errors); **dense→generate smoke** →
  *"Microsoft spent $32,488 million on R&D"* (correct gold figure, cited [1], 2,081 tok, via Ollama at $0).
  **Not done (honest):** live browser screenshot (no Playwright installed) and a full click-through agentic run
  in the UI (the loop is already unit-tested + Gemini-demoed in Phase 5; a live CPU agentic answer is multi-minute
  — surfaced in the UI spinner/copy, not hidden).
- **Known display caveat (pre-existing, NOT a UI bug):** MSFT/table-dense filings still show noisy "section"
  labels on exhibit cards — the Phase 0/1 chunking-metadata weakness → chunking-iteration lever.
- **Next:** Phase 7 (Dockerfile + HF Spaces). Optional free lever: chunking iteration. RAGAS still on hold.

### Phase 5 (agentic loop) — 2026-07-01 — ✅ BUILT + REVIEWED + DEMOED (full 53-Q eval still quota-blocked)
- **Built `src/agent.py`** — LangGraph `StateGraph`: `plan → retrieve → reason → critique →
  (retry | done)`. **plan** decomposes a question into 1 focused sub-query per company+metric (the fix for
  multi-hop: single-shot top-k can't cover 2 entities); **retrieve** runs each sub-query and **round-robin
  merges** so every entity is represented (dedup by chunk_id, capped `AGENT_MAX_PASSAGES=10`); **reason**
  drafts a cited answer (reuses `generate.SYSTEM`); **critique** LLM-judges sufficiency + proposes fresh
  follow-up queries; router loops back until sufficient / `iterations>=AGENT_MAX_ITERS (3)` / no new
  queries. LLM **and** retriever are injectable → whole graph tested with a fake LLM at **$0 quota**
  (22 assertions: decomposition, merge coverage, retry, cap, dedup, usage/llm_call accounting). Registered
  as `--label agentic` in `run_eval.py`. Tokens/latency/llm_calls tracked per run.
- **Adversarial review (9-agent workflow) caught + FIXED 3 quota-cost bugs before spending a single call:**
  (1) **[med] `_parse_json` greedy `{.*}`** grabbed first-to-last brace → broke on Gemini replies with
  braces *outside* the object (two objects / example-then-real / prose braces), silently killing
  decomposition (plan → no split) and forcing early critique-stop. → rewrote as a quote/escape-aware
  **balanced-brace** parser (de-fence → whole-text → each top-level object) + trace flag on parse-fail so
  degradation is visible. (2) **[low] recursion vs MAX_ITERS**: `recursion_limit=25` const could trip
  *before* the iter cap if `AGENT_MAX_ITERS≥8` (uncaught → crash mid-eval, quota lost). → **derive**
  `recursion_limit=max(const, max_iters*3+2)` and use `graph.stream` so a backstop trip returns best-so-far
  instead of raising. (3) **[low] empty retrieval** still called reason+critique over empty context (2
  wasted calls). → short-circuit `no_context` node → refuse with **0** extra LLM calls.
- **Live demo on real Gemini (the documented multi-hop weakness), honest A/B:**
  - **Amazon-vs-Alphabet — CLEAN WIN.** Baseline dense: retrieves 5×GOOGL / **0×AMZN** → *refuses*. Agent:
    decomposes → merges **5×AMZN + 5×GOOGL** → answers correctly *"Amazon $716,924M [5][9] vs Alphabet
    $402,836M [6][8]… ~$314,088M higher"* (delta exact). **1 iter, 3 calls, 11.6K tok, 19.8s.**
  - **Alphabet-vs-Meta — honest partial.** Agent decomposition **fixes entity coverage** (META 0→retrieved)
    but the specific **Meta $200,966 revenue chunk sits at dense pool rank 15**, and **rerank@5 also misses
    it** (verified free) → agent gives Alphabet's figure, faithfully refuses Meta, critique retries to the
    cap (**3 iters, 7 calls, 27.9K tok, 88s**). Root cause = the pre-existing **table/figure retrieval
    depth** weakness → the **chunking-iteration lever**, NOT entity coverage (which the agent solved).
- **Cost profile (report honestly):** clean multi-hop ≈ **3 calls/Q**; retry-to-cap ≈ **7 calls/Q**.
  Default `AGENT_RETRIEVER=dense` (fast); `rerank` available but ~63s/sub-query on CPU. **Spent ~13 of
  today's ~20 free calls** (1 smoke + 2×baseline + Q1 agent 7 + Q2 agent 3); free retrieval diagnostics
  did the rest. **Full 53-Q `--label agentic` RAGAS run deferred** until the 20/day cap lifts.

### Phase 3 + 4 (hybrid + reranker) — 2026-06-29 — ✅ COMPLETE (measured free, no LLM)
- **Phase 3 hybrid** (`retrieve.hybrid()`: dense Chroma + BGE-M3 sparse lexical dot-product, RRF k=60 over
  top-20 each): **no gain** — hit-rate 0.755→0.736, table/figure 0.714→0.667. Equal-weight RRF dilutes
  strong dense matches on this corpus. **Dropped** (kept dense as the candidate source). Per spec: documented.
- **Phase 4 reranker** (`retrieve.rerank()`): ⚠️ **FlagEmbedding 1.4.0 `FlagReranker` breaks on transformers
  5.x** (`XLMRobertaTokenizer.prepare_for_model` removed) → reimplemented via `transformers`
  `AutoModelForSequenceClassification` + sigmoid (same bge-reranker-v2-m3 weights). **Reranking is the win,
  but only at `RERANK_MAX_LENGTH=1024`:** at the default 512 it looked useless (0.755 hit, MRR 0.525, 40×
  slower) because **42% of gold figures sit past 512 tokens** (chunks avg 2460 chars) → cross-encoder scored
  them blind. At 1024 (full chunk visibility): **hit 0.755→0.830 (+7.5), table/figure 0.714→0.810 (+9.6),
  MRR 0.577→0.632**. Cost: **~63s/query on CPU** (vs 0.9s dense) — accuracy-max config, not interactive default.
- **Diagnostic** (`scratchpad/diagnose_retrieval.py` logic): dense recall@5=0.755 vs **recall@20=0.906** →
  ~8 pts still sit in pool-miss questions (chunking-iteration target). Eval set re-verified **53/53 correct**
  by a 9-agent adversarial workflow.
- **UI (Phase 6 scaffold):** `app/chat.py` Streamlit chat boots (localhost:8765); retrieval works with no API
  key, generation auto-enables when `GOOGLE_API_KEY` is set. Default retriever = dense (fast); reranker opt-in.
- **Lever:** retrieval phases measured fully free (hit-rate/MRR, no LLM). Next free lever = chunking iteration.

### Phase 2 (eval harness) — 2026-06-29 — ⚠️ PARTIAL (retrieval baseline done; RAGAS quota-blocked)
- **Built:** `eval/questions.jsonl` (**53 grep-verified Qs**: 24 single-fact, 21 table/figure, 8 multi-hop,
  all figures confirmed in source by 3 extraction subagents); `eval/run_eval.py` (RAGAS + in-code metrics,
  `--retrieval-only` and `--limit` flags); `src/embeddings.py` (BGE-M3 LangChain adapter reusing the
  retrieval model, lock-serialized). RAGAS needs a **VertexAI import shim** (ragas 0.4.3 references a
  removed `langchain_community.chat_models.vertexai`) — applied at top of run_eval.py.
- **Retrieval baseline (free, no LLM): hit-rate@5 = 0.755, MRR = 0.577.** By category: single-fact 0.792,
  multi-hop 0.750, **table/figure 0.714 (MRR 0.441 — weakest)**. XOM + 2 multi-hop questions miss. These
  are the free, primary bar for Phases 3-4.
- **🚧 BLOCKER — free Gemini quota is 20 requests/day/model** (`gemini-2.5-flash` quotaValue 20; Google cut
  free quotas Dec 2025). Full RAGAS over 53 Qs (~300+ LLM calls, ~1M+ tokens/day) is impossible on free
  Gemini. Groq free also token-capped (70b=100K TPD, 8b=500K TPD) vs our ~5K tokens/query. **Decision
  pending** (paid Gemini ~$1 total / Groq free + reduced set / spread free over days w/ cache).
- **Smoke test (3 Qs, before quota hit):** faithfulness 0.667, answer_relevancy 1.0, context_precision
  0.725, context_recall 1.0 — confirms the RAGAS path works; metric column names captured.
- **Key lever for free viability:** retrieval metrics (hit-rate/MRR) need NO LLM → Phases 3-4 gains can be
  measured fully free; reserve scarce LLM calls for periodic RAGAS faithfulness spot-checks.

### Phase 0 + 1 (baseline) — 2026-06-29 — ✅ COMPLETE (gate passed)
- **Done:** repo scaffolded; `uv` venv + all deps installed; imports verified vs transformers 5.12.1;
  downloaded 8 latest 10-Ks (AAPL/MSFT/NVDA/AMZN/GOOGL/META/JPM/XOM, FY2025–26); ingest → **2321
  chunks** after `MIN_CHUNK_CHARS=50` filter (tables preserved); BGE-M3 embed → **2321 vectors in
  Chroma** (`athena_10k`) + `sparse_weights.jsonl`. Full baseline pipeline runs end-to-end.
- **Embed cost:** ~89 min on CPU for 2321 chunks @ max_length=1024 (one-time). Plan for this on re-embed.
- **Spec gate (5 hand questions):** PASSED. Citations map to real retrieved passages; figures verified
  present in source (Apple net sales $416,161M, MSFT R&D $32,488M, JPM deposits $2,559,320M). Model
  correctly **refuses** instead of hallucinating when context is missing.
- **Honest baseline weaknesses (motivate later phases):**
  1. **Multi-hop cross-company fails** — "Compare Alphabet vs Meta revenue" retrieved 5/5 GOOGL chunks,
     0 META → model refused. Dense top-k can't cover two entities at once. (Hybrid/rerank/agentic should help.)
  2. **Section metadata is poor for table-dense filings** (MSFT, JPM): header splitter yields table-fragment
     "section" labels instead of clean Item headers → noisy citations. **Chunking iteration target.**
- **Decisions:** Chroma + in-code RRF; Gemini 2.5 (free) gen+judge; chunk_size=3000 / max_length=1024.
- **Next:** Phase 2 — eval harness (RAGAS + hit-rate/MRR/latency/cost) to quantify this baseline as the bar.

<!-- Template:
### Phase N — <name> — <date>
- Done:  / Metrics (vs prev layer):  / Decisions:  / Open issues:  / Next:
-->
