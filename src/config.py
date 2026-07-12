"""Central configuration: paths, model IDs, API keys, retrieval defaults.

Everything tunable lives here so the rest of the pipeline reads from one place.
Values can be overridden via environment variables (loaded from a local .env).
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
CHROMA_DIR = DATA_DIR / "chroma"
EVAL_DIR = ROOT / "eval"
RESULTS_DIR = EVAL_DIR / "results"
SPARSE_WEIGHTS_PATH = CORPUS_DIR / "sparse_weights.jsonl"

for _d in (CORPUS_DIR, CHROMA_DIR, EVAL_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Models ----------------------------------------------------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
GEN_MODEL = os.getenv("GEN_MODEL", "gemini-2.5-flash")          # generation (gemini backend)
EVAL_MODEL = os.getenv("EVAL_MODEL", "gemini-2.5-flash-lite")   # RAGAS judge (higher daily quota)

# --- LLM backend -----------------------------------------------------------
# "gemini" (free-tier API, 20 req/day/model cap) or "ollama" (local, free + unlimited,
# CPU-only here). Ollama is the default-free path for generation + the agentic loop + UI;
# reserve scarce Gemini calls for an authoritative RAGAS judge (see build log).
LLM_BACKEND = os.getenv("LLM_BACKEND", "gemini")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "300"))  # CPU prefill of big RAG contexts is slow

# --- API keys / identity ---------------------------------------------------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# SEC requires a contact identity ("Name email") in the User-Agent header.
SEC_IDENTITY = os.getenv("SEC_IDENTITY", "Athena Research yaduvxnshi@gmail.com")

# --- Vector store ----------------------------------------------------------
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "athena_10k")

# --- Chunking --------------------------------------------------------------
# MarkdownHeaderTextSplitter gives header-aware sections; a secondary char split
# caps chunk size so BGE-M3 (max_length below) doesn't truncate. ~3000 chars ~= 750 tokens.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "3000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "300"))
MIN_CHUNK_CHARS = int(os.getenv("MIN_CHUNK_CHARS", "50"))  # drop header-only / empty fragments

# --- Embedding -------------------------------------------------------------
EMBED_MAX_LENGTH = int(os.getenv("EMBED_MAX_LENGTH", "1024"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "8"))
# Reranker truncates (query, passage) pairs at this many tokens. Must cover the whole
# chunk (max ~750 tok) or the cross-encoder scores table figures it never saw -> demotes them.
RERANK_MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "1024"))

# --- Retrieval defaults ----------------------------------------------------
DENSE_TOP_K = int(os.getenv("DENSE_TOP_K", "5"))      # passages into generation (baseline)
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "20"))     # candidate pool for hybrid/rerank phases
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))    # passages kept after rerank

# --- Agentic loop (Phase 5) ------------------------------------------------
# plan -> retrieve -> reason -> critique -> (rewrite & retry | done).
# MAX_ITERS is the real cap (enforced in the router); RECURSION_LIMIT is a
# LangGraph backstop that should only trip on a wiring bug. One pass = 3 super-
# steps (retrieve/reason/critique) + 1 for plan, so 3 iters needs ~10 -> 25 is safe.
AGENT_MAX_ITERS = int(os.getenv("AGENT_MAX_ITERS", "3"))
AGENT_TOP_K = int(os.getenv("AGENT_TOP_K", "5"))          # passages kept per sub-query
AGENT_MAX_PASSAGES = int(os.getenv("AGENT_MAX_PASSAGES", "10"))  # cap into the reason prompt
AGENT_RETRIEVER = os.getenv("AGENT_RETRIEVER", "dense")   # "dense" (fast) or "rerank" (slow, accurate)
AGENT_RECURSION_LIMIT = int(os.getenv("AGENT_RECURSION_LIMIT", "25"))

# --- Demo cost guard (public paid-LLM deploy) ------------------------------
# 0 = disabled, so local dev / CLI / eval are never capped. Set BOTH on the public
# Space to bound Gemini spend: a process-wide daily cap + a per-browser-session cap.
# Enforced at the Gemini chokepoint in llm.py so the agent's 3-7 calls/question count.
ATHENA_DAILY_LLM_CAP = int(os.getenv("ATHENA_DAILY_LLM_CAP", "0"))
ATHENA_SESSION_LLM_CAP = int(os.getenv("ATHENA_SESSION_LLM_CAP", "0"))

# --- Corpus ----------------------------------------------------------------
# ~8 large-cap 10-Ks across sectors for table + multi-hop coverage.
TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "XOM"]


def require_google_key() -> str:
    """Return the Google API key or raise a clear error if it's missing."""
    if not GOOGLE_API_KEY:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey "
            "and put it in a .env file (see .env.example)."
        )
    return GOOGLE_API_KEY
