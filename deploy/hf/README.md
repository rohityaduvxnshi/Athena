---
title: Athena — Agentic RAG over SEC 10-Ks
emoji: 🏛️
colorFrom: indigo
colorTo: gray
sdk: streamlit
sdk_version: 1.58.0
app_file: app/chat.py
python_version: "3.12"
pinned: false
short_description: Grounded, inline-cited answers over eight large-cap 10-K filings.
startup_duration_timeout: 1h
---

# Athena

Agentic RAG over SEC 10-K filings — grounded, **inline-cited** answers to competitive-intelligence
questions across **AAPL · MSFT · NVDA · AMZN · GOOGL · META · JPM · XOM**.

- **Retrieval:** BGE-M3 dense over a persisted Chroma index (2,321 chunks) — runs on CPU, no API.
- **Generation:** Gemini 2.5-flash, answers grounded only in retrieved passages (refuses otherwise).
- **Agentic mode:** decomposes multi-hop questions, retrieves per entity, and retries until the
  context is sufficient — with a visible plan → retrieve → reason → critique trail.

This public demo caps LLM calls to bound cost; retrieval always works. Full source, evaluation
(hit@5 0.83 / MRR 0.63 with the reranker), and write-up:
**https://github.com/rohityaduvxnshi/Athena**
