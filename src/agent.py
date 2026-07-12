"""Phase 5 — agentic retrieval loop (LangGraph).

    plan -> retrieve -> reason -> critique -> (rewrite & retry | done)

The loop targets the multi-hop weakness of single-shot dense/hybrid/rerank retrieval:
a 2-entity question ("Compare Alphabet vs Meta revenue") can't be covered by one top-k
pull, so all three earlier retrievers miss it. Here the PLANNER decomposes the question
into one focused sub-query per entity+metric, RETRIEVE merges their passages (round-robin
so every entity is represented), REASON drafts a cited answer, and CRITIQUE decides whether
to rewrite-and-retry — bounded by AGENT_MAX_ITERS plus a recursion_limit backstop.
Tokens / latency / llm-call count are tracked from day one (spec: cap agent cost).

The LLM is injected (default = src.llm.complete) so the whole graph can be exercised with a
fake LLM at zero API cost — see scratchpad tests. Retrieval is local (no quota).

Run from repo root:  python -m src.agent "Compare Alphabet vs Meta revenue in FY2025"
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.graph import END, StateGraph  # noqa: E402

try:
    from langgraph.errors import GraphRecursionError  # noqa: E402
except ImportError:  # pragma: no cover - fallback if the error moves between versions
    GraphRecursionError = RecursionError  # type: ignore[assignment,misc]

from src.config import (  # noqa: E402
    AGENT_MAX_ITERS,
    AGENT_MAX_PASSAGES,
    AGENT_RECURSION_LIMIT,
    AGENT_RETRIEVER,
    AGENT_TOP_K,
)
from src.generate import SYSTEM, _format_context  # noqa: E402
from src.llm import complete  # noqa: E402
from src.retrieve import dense, rerank  # noqa: E402

RETRIEVERS: dict[str, Callable] = {"dense": dense, "rerank": rerank}

# Matches generate.SYSTEM's mandated refusal so the empty-context path reads identically.
REFUSAL = "I don't have enough information in the retrieved passages to answer."


class AgentState(TypedDict, total=False):
    question: str
    queries: list[str]                    # sub-queries to run on the NEXT retrieve step
    queries_done: list[str]               # sub-queries already retrieved (dedup guard)
    results_by_query: dict[str, list]     # query -> its top-k passages (for round-robin merge)
    passages: list[dict]                  # merged, deduped passages fed to reason
    answer: str
    sufficient: bool
    iterations: int
    llm_calls: int
    usage: dict
    trace: list[str]


# --- helpers ---------------------------------------------------------------
def _merge_usage(acc: dict, new: dict) -> dict:
    """Accumulate per-model {input,output,total}_tokens across LLM calls."""
    for model, u in (new or {}).items():
        slot = acc.setdefault(model, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            slot[key] += int(u.get(key, 0) or 0)
    return acc


def _balanced_objects(s: str) -> list[str]:
    """Return each top-level {...} substring, quote/escape-aware so braces inside string
    values don't break balancing. Handles multiple objects and nested braces."""
    objs, depth, start = [], 0, -1
    in_str = esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start != -1:
                objs.append(s[start : i + 1])
                start = -1
    return objs


def _parse_json(text: str) -> dict | None:
    """Extract a JSON object from an LLM reply. Tolerates ```json fences and prose, and —
    unlike a greedy `{.*}` — does NOT choke when the reply contains braces OUTSIDE the
    intended object (two objects, an example object then the real one, prose braces). Tries
    the whole (de-fenced) text first, then each balanced top-level object; first dict wins."""
    if not text:
        return None
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", s, re.DOTALL)
    if fence:
        s = fence.group(1).strip()
    for cand in [s, *_balanced_objects(s)]:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _clean_queries(raw, limit: int = 4) -> list[str]:
    out, seen = [], set()
    for x in raw or []:
        s = str(x).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out[:limit]


# --- graph -----------------------------------------------------------------
def build_graph(
    llm_fn: Callable = complete,
    retriever_name: str = AGENT_RETRIEVER,
    k: int = AGENT_TOP_K,
    max_iters: int = AGENT_MAX_ITERS,
    retriever: Callable | None = None,
):
    """Compile the plan/retrieve/reason/critique graph with an injectable LLM + retriever.

    Pass `retriever` to override the named retriever directly (used by tests to avoid
    loading BGE-M3 / Chroma)."""
    retriever = retriever or RETRIEVERS[retriever_name]

    def plan(state: AgentState) -> dict:
        q = state["question"]
        prompt = (
            "You plan retrieval for a QA system over SEC 10-K filings (companies: Apple, "
            "Microsoft, NVIDIA, Amazon, Alphabet, Meta, JPMorgan, ExxonMobil).\n"
            "Decompose the QUESTION into 1-4 focused search queries — ONE per distinct "
            "company+metric the answer needs. A single-company fact needs ONE query; a "
            "comparison across N companies needs N queries (one per company).\n"
            'Return ONLY JSON: {"reasoning": "<short>", "queries": ["q1", "q2", ...]}\n\n'
            f"QUESTION: {q}"
        )
        out = llm_fn(prompt)
        parsed = _parse_json(out["text"])
        queries = _clean_queries((parsed or {}).get("queries")) or [q]
        note = "" if parsed is not None else "  [JSON parse FAILED -> no decomposition]"
        return {
            "queries": queries,
            "queries_done": [],
            "results_by_query": {},
            "passages": [],
            "iterations": 0,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "usage": _merge_usage(dict(state.get("usage", {})), out["usage"]),
            "trace": state.get("trace", []) + [f"plan: {len(queries)} sub-quer(y/ies) {queries}{note}"],
        }

    def retrieve(state: AgentState) -> dict:
        results = dict(state.get("results_by_query", {}))
        done = list(state.get("queries_done", []))
        new_queries = [q for q in state.get("queries", []) if q not in done]
        for q in new_queries:
            results[q] = retriever(q, k)
            done.append(q)

        # Round-robin across every sub-query's list so each entity is represented even if
        # one entity's passages score higher across the board; dedup by chunk_id, then cap.
        merged, seen = [], set()
        lists = list(results.values())
        depth = max((len(lst) for lst in lists), default=0)
        for i in range(depth):
            for lst in lists:
                if i < len(lst):
                    p = lst[i]
                    if p["chunk_id"] not in seen:
                        seen.add(p["chunk_id"])
                        merged.append(p)
            if len(merged) >= AGENT_MAX_PASSAGES:
                break
        merged = merged[:AGENT_MAX_PASSAGES]
        return {
            "results_by_query": results,
            "passages": merged,
            "queries_done": done,
            "trace": state.get("trace", [])
            + [f"retrieve: +{len(new_queries)} quer(y/ies) -> {len(merged)} merged passages"],
        }

    def reason(state: AgentState) -> dict:
        passages = state.get("passages", [])
        prompt = (
            f"{SYSTEM}\n\n=== CONTEXT ===\n{_format_context(passages)}\n\n"
            f"=== QUESTION ===\n{state['question']}\n\n=== ANSWER ===\n"
        )
        out = llm_fn(prompt)
        return {
            "answer": out["text"],
            "llm_calls": state.get("llm_calls", 0) + 1,
            "usage": _merge_usage(dict(state.get("usage", {})), out["usage"]),
            "trace": state.get("trace", []) + [f"reason: drafted answer over {len(passages)} passages"],
        }

    def critique(state: AgentState) -> dict:
        iterations = state.get("iterations", 0) + 1
        digest = "\n".join(
            f"[{i}] {p['metadata'].get('company', '?')}: {p['text'][:200].strip()}"
            for i, p in enumerate(state.get("passages", []), 1)
        )
        prompt = (
            "You audit a DRAFT answer for a SEC 10-K QA system. Decide if it fully and "
            "correctly answers the QUESTION using ONLY the CONTEXT, with every required "
            "figure actually present. If anything is missing — e.g. a second company in a "
            "comparison whose figure is absent, or a number not supported by the context — "
            "mark it NOT sufficient and propose focused follow-up search queries to fill the gap.\n"
            'Return ONLY JSON: {"sufficient": true|false, "missing": "<what & why>", '
            '"followup_queries": ["<new query>", ...]}\n\n'
            f"QUESTION: {state['question']}\n\nDRAFT ANSWER: {state.get('answer', '')}\n\n"
            f"CONTEXT DIGEST:\n{digest}"
        )
        out = llm_fn(prompt)
        data = _parse_json(out["text"])
        # Fail-safe default = sufficient (stop) so a malformed judge reply never burns quota looping.
        parse_failed = data is None
        data = data or {}
        sufficient = bool(data.get("sufficient", True))
        followups = [q for q in _clean_queries(data.get("followup_queries"))
                     if q not in state.get("queries_done", [])]
        if parse_failed:
            note = "  [JSON parse FAILED -> defaulting sufficient=True]"
        else:
            note = "" if sufficient else f" missing={str(data.get('missing', ''))[:80]!r}"
        return {
            "iterations": iterations,
            "sufficient": sufficient,
            "queries": followups,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "usage": _merge_usage(dict(state.get("usage", {})), out["usage"]),
            "trace": state.get("trace", [])
            + [f"critique: sufficient={sufficient} iter={iterations}{note}"],
        }

    def no_context(state: AgentState) -> dict:
        """Retrieval came back empty (e.g. misconfigured index): refuse WITHOUT spending
        the reason+critique LLM calls that would only see empty context."""
        return {
            "answer": REFUSAL,
            "sufficient": True,
            "trace": state.get("trace", [])
            + ["no_context: retrieval empty -> refused, skipped reason+critique (0 LLM calls)"],
        }

    def after_retrieve(state: AgentState) -> str:
        return "reason" if state.get("passages") else "empty"

    def route(state: AgentState) -> str:
        if state.get("sufficient"):
            return "done"
        if state.get("iterations", 0) >= max_iters:
            return "done"
        if not state.get("queries"):  # nothing new to try
            return "done"
        return "retry"

    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("retrieve", retrieve)
    g.add_node("reason", reason)
    g.add_node("critique", critique)
    g.add_node("no_context", no_context)
    g.set_entry_point("plan")
    g.add_edge("plan", "retrieve")
    g.add_conditional_edges("retrieve", after_retrieve, {"reason": "reason", "empty": "no_context"})
    g.add_edge("no_context", END)
    g.add_edge("reason", "critique")
    g.add_conditional_edges("critique", route, {"retry": "retrieve", "done": END})
    return g.compile()


def run(
    question: str,
    retriever_name: str = AGENT_RETRIEVER,
    k: int = AGENT_TOP_K,
    max_iters: int = AGENT_MAX_ITERS,
    llm_fn: Callable = complete,
    retriever: Callable | None = None,
) -> dict:
    """Run the agentic loop. Returns {question, answer, passages, usage, iterations,
    llm_calls, latency_s, trace}. Shape overlaps generate.answer() so run_eval can treat
    it like any other retriever+generator."""
    graph = build_graph(
        llm_fn=llm_fn, retriever_name=retriever_name, k=k, max_iters=max_iters, retriever=retriever
    )
    # The router (iterations >= max_iters) is the real cap; recursion_limit is only a
    # backstop, so it must always exceed the worst case (plan=1 + 3 supersteps/iter, +1 slack)
    # even if AGENT_MAX_ITERS is env-overridden higher than the default the constant assumes.
    recursion_limit = max(AGENT_RECURSION_LIMIT, max_iters * 3 + 2)
    init: dict = {"question": question, "usage": {}, "trace": [], "llm_calls": 0}
    t0 = time.time()
    final = init
    # stream(values) so a backstop trip still returns the best-so-far state (and its already-
    # spent tokens) instead of raising out of run() and crashing the whole eval harness.
    try:
        for state in graph.stream(
            init, config={"recursion_limit": recursion_limit}, stream_mode="values"
        ):
            final = state
    except GraphRecursionError:
        final = {
            **final,
            "answer": final.get("answer") or REFUSAL,
            "trace": final.get("trace", []) + ["ABORTED: recursion backstop hit -> best-so-far"],
        }
    return {
        "question": question,
        "answer": final.get("answer", ""),
        "passages": final.get("passages", []),
        "usage": final.get("usage", {}),
        "iterations": final.get("iterations", 0),
        "llm_calls": final.get("llm_calls", 0),
        "latency_s": time.time() - t0,
        "trace": final.get("trace", []),
    }


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python -m src.agent "your question"')
        raise SystemExit(1)
    question = " ".join(sys.argv[1:])
    res = run(question)

    print(f"Q: {question}\n")
    print(res["answer"], "\n")
    print("--- trace ---")
    for step in res["trace"]:
        print("  " + step)
    total = sum(u.get("total_tokens", 0) for u in res["usage"].values())
    print(
        f"\niterations={res['iterations']}  llm_calls={res['llm_calls']}  "
        f"latency={res['latency_s']:.1f}s  tokens={total}"
    )
    print("\n--- citations ---")
    for i, p in enumerate(res["passages"], 1):
        m = p["metadata"]
        print(f"[{i}] {m.get('company')} — {str(m.get('section', ''))[:50]}  ({p.get('chunk_id')})")


if __name__ == "__main__":
    main()
