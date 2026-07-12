"""Athena — chat UI over SEC 10-K filings: grounded, cited answers with a visible
provenance trail (plan -> retrieve -> reason -> critique).

Retrieval runs locally (BGE-M3 on CPU, no API). Generation uses whatever LLM_BACKEND
points at (default: local Ollama, free) — set it in .env. If the model is offline the
UI degrades to retrieval-only (passages, no generated answer) instead of breaking.

Design: "bond paper / banknote viridian". Signature = the provenance spine, a left-margin
audit trail that makes the agentic loop legible; citations are first-class chips that tie
each figure to its source exhibit. Theme palette lives in .streamlit/config.toml.

Run from repo root:  streamlit run app/chat.py    (serves http://localhost:8765)
"""
from __future__ import annotations

import html
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # for ui_format

import streamlit as st  # noqa: E402

from src.agent import run as agent_run  # noqa: E402
from src.generate import answer_from  # noqa: E402
from src.llm import DemoLimitReached, active_model, ensure_llm_ready  # noqa: E402
from src.retrieve import dense, hybrid, rerank  # noqa: E402
from ui_format import answer_to_html, spine_step  # noqa: E402

RETRIEVERS = {"dense": dense, "hybrid": hybrid, "rerank": rerank}
MODES = {
    "Dense — fast (~1s)": "dense",
    "Hybrid — dense + sparse": "hybrid",
    "Reranked — most accurate, slow": "rerank",
    "Agentic — multi-hop decompose + retry": "agentic",
}
EXAMPLES = [
    "What was Apple's total net sales in the latest fiscal year?",
    "How much did Microsoft spend on research and development?",
    "Compare Amazon's and Alphabet's total revenue.",
]
REFUSAL = "I don't have enough information in the retrieved passages to answer."
DEMO_LIMIT_MSG = (
    "🌙 **Demo limit reached.** This public demo caps LLM calls to bound cost. "
    "Retrieval still works — the passages below are live. Toggle off *Generate answer* "
    "for unlimited retrieval, or run Athena locally for full generation (see GitHub)."
)

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,900&family=Newsreader:opsz,wght@6..72,400;6..72,500&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root{
  --paper:#F0EFE9; --panel:#E7E5DC; --exhibit:#F6F5F0; --ink:#191D1F; --muted:#6A6E68;
  --rule:#D5D3C9; --accent:#1F5C46; --accent-soft:#E3EAE2; --amber:#9A5B2E;
  --serif:'Newsreader',Georgia,'Times New Roman',serif;
  --display:'Fraunces',Georgia,serif;
  --mono:'IBM Plex Mono',ui-monospace,Menlo,Consolas,monospace;
}
.stApp,[data-testid="stAppViewContainer"]{background:var(--paper);}
.stApp{font-family:var(--serif);color:var(--ink);}
.block-container{max-width:1080px;padding-top:1.3rem !important;}

/* letterhead */
.letterhead{border-bottom:2px solid var(--ink);padding:0 0 .7rem;margin:0 0 1.8rem;
  display:flex;align-items:flex-end;justify-content:space-between;flex-wrap:wrap;gap:.7rem;}
.lh-left{display:flex;align-items:baseline;gap:1.1rem;flex-wrap:wrap;}
.wordmark{font-family:var(--display);font-weight:900;font-size:2.6rem;letter-spacing:.01em;
  color:var(--ink);line-height:.95;font-optical-sizing:auto;}
.tagline{font-family:var(--serif);font-style:italic;color:var(--muted);font-size:1rem;max-width:42ch;}
.status{font-family:var(--mono);font-size:.72rem;color:var(--muted);text-align:right;line-height:1.6;}
.status .dot{color:var(--accent);} .status .off{color:var(--amber);}

/* question + response sheet */
.qa{margin:0 0 2.8rem;}
.question{font-family:var(--display);font-weight:600;font-size:1.5rem;line-height:1.34;color:var(--ink);
  display:flex;gap:.7rem;align-items:baseline;margin:0 0 1.2rem;}
.q-mark{font-family:var(--mono);font-size:.78rem;font-weight:500;color:var(--paper);background:var(--ink);
  padding:.1rem .42rem;border-radius:3px;align-self:flex-start;}
.sheet{display:grid;grid-template-columns:172px 1fr;gap:1.9rem;align-items:start;}
@media(max-width:820px){.sheet{grid-template-columns:1fr;gap:1.1rem;}}

/* provenance spine — the signature element */
.spine-h{font-family:var(--mono);font-size:.64rem;letter-spacing:.16em;text-transform:uppercase;
  color:var(--muted);margin:0 0 .85rem;}
.spine ol{list-style:none;margin:0;padding:0 0 0 1.15rem;border-left:1px solid var(--rule);
  display:flex;flex-direction:column;gap:.95rem;}
.spine .node{position:relative;}
.spine .node::before{content:"";position:absolute;left:-1.63rem;top:.22rem;width:9px;height:9px;
  border-radius:50%;background:var(--paper);border:2px solid var(--muted);}
.node.ink::before{border-color:var(--ink);}
.node.ok::before{border-color:var(--accent);background:var(--accent);}
.node.retry::before{border-color:var(--amber);background:var(--amber);}
.node.warn::before{border-color:var(--amber);}
.node-t{display:block;font-family:var(--mono);font-size:.74rem;font-weight:500;color:var(--ink);}
.node-d{display:block;font-family:var(--mono);font-size:.65rem;color:var(--muted);line-height:1.45;
  word-break:break-word;margin-top:.12rem;}

/* answer + citations */
.answer{font-family:var(--serif);font-size:1.14rem;line-height:1.68;color:var(--ink);max-width:66ch;}
.answer p{margin:0 0 .9rem;} .answer p:last-child{margin-bottom:0;}
.answer.retrieval-only{color:var(--muted);font-style:italic;font-size:1.02rem;}
a.cite{font-family:var(--mono);font-size:.6em;font-weight:500;color:var(--accent);background:var(--accent-soft);
  border-radius:3px;padding:.08em .34em;margin:0 .07em;text-decoration:none;vertical-align:.38em;line-height:1;}
a.cite:hover{background:var(--accent);color:var(--paper);}
a.cite:focus-visible{outline:2px solid var(--accent);outline-offset:2px;}
.metrics{font-family:var(--mono);font-size:.71rem;color:var(--muted);margin:1.2rem 0 1.7rem;
  padding-top:.55rem;border-top:1px dotted var(--rule);}

/* exhibits (retrieved passages) */
.ex-h{font-family:var(--mono);font-size:.64rem;letter-spacing:.16em;text-transform:uppercase;
  color:var(--muted);margin:0 0 .75rem;}
.exhibit{border:1px solid var(--rule);border-radius:5px;background:var(--exhibit);padding:.7rem .85rem;margin:0 0 .6rem;}
.exhibit:target{border-color:var(--accent);box-shadow:0 0 0 2px var(--accent-soft);}
.ex-head{display:flex;align-items:center;gap:.55rem;flex-wrap:wrap;font-family:var(--mono);font-size:.73rem;}
.ex-n{background:var(--accent);color:var(--paper);border-radius:3px;padding:.06rem .42rem;font-weight:500;}
.ex-co{font-weight:500;color:var(--ink);} .ex-sec{color:var(--muted);}
.ex-score{margin-left:auto;color:var(--accent);}
.ex-more{margin:.5rem 0 .2rem;}
.ex-more summary{font-family:var(--mono);font-size:.69rem;color:var(--muted);cursor:pointer;list-style-position:inside;}
.ex-more summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px;}
.ex-body{font-family:var(--serif);font-size:.95rem;line-height:1.6;color:var(--ink);white-space:pre-wrap;
  margin-top:.55rem;max-height:22rem;overflow:auto;padding-right:.4rem;}
.ex-stamp{font-family:var(--mono);font-size:.59rem;color:var(--muted);margin-top:.55rem;opacity:.85;}
.ex-empty{font-family:var(--mono);font-size:.75rem;color:var(--muted);}

/* empty state */
.empty{border:1px dashed var(--rule);border-radius:6px;padding:1.6rem 1.7rem;margin:.4rem 0 2rem;background:var(--exhibit);}
.empty-h{font-family:var(--display);font-weight:600;font-size:1.2rem;color:var(--ink);margin:0 0 .35rem;}
.empty-p{font-family:var(--serif);color:var(--muted);margin:0 0 1.05rem;max-width:58ch;}
.empty ul{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:.55rem;}
.empty li{font-family:var(--serif);font-size:1.04rem;color:var(--ink);padding-left:1.1rem;position:relative;}
.empty li::before{content:"\\203A";position:absolute;left:0;color:var(--accent);font-family:var(--mono);}

/* sidebar as a control ledger */
[data-testid="stSidebar"]{background:var(--panel);border-right:1px solid var(--rule);}
[data-testid="stSidebar"] *{font-family:var(--serif);}
.ledger-h{font-family:var(--mono) !important;font-size:.68rem;letter-spacing:.16em;text-transform:uppercase;
  color:var(--muted);margin:.2rem 0 1.1rem;}
.ledger-corpus{font-family:var(--mono) !important;font-size:.65rem;color:var(--muted);line-height:1.7;
  margin-top:1.5rem;padding-top:1rem;border-top:1px solid var(--rule);}
[data-testid="stChatInput"] textarea{font-family:var(--serif);font-size:1.02rem;}
@media(prefers-reduced-motion:reduce){*{animation:none !important;transition:none !important;}}
</style>"""


# --- HTML builders (controlled DOM; every dynamic string is html.escape'd) --------------
def _spine_html(trace: list[str]) -> str:
    nodes = []
    for line in trace:
        title, detail, state = spine_step(line)
        nodes.append(
            f'<li class="node {state}"><span class="node-t">{html.escape(title)}</span>'
            f'<span class="node-d">{html.escape(detail[:96])}</span></li>'
        )
    return f'<aside class="spine"><div class="spine-h">Provenance</div><ol>{"".join(nodes)}</ol></aside>'


def _exhibit_html(i: int, p: dict) -> str:
    m = p.get("metadata", {})
    co = html.escape(str(m.get("company", "?")))
    sec = html.escape(str(m.get("section", ""))[:80])
    cid = html.escape(str(p.get("chunk_id", "")))
    body = html.escape(p.get("text", "")[:4000])  # ponytail: cap DOM size; passages avg ~2.5k chars
    return (
        f'<div class="exhibit" id="ex-{i}"><div class="ex-head"><span class="ex-n">{i}</span>'
        f'<span class="ex-co">{co} 10-K</span><span class="ex-sec">{sec}</span>'
        f'<span class="ex-score">{p.get("score", 0.0):.3f}</span></div>'
        f'<details class="ex-more"><summary>Show passage</summary><div class="ex-body">{body}</div></details>'
        f'<div class="ex-stamp">{cid}</div></div>'
    )


def _metrics_line(res: dict, model: str) -> str:
    parts = [f'{res["latency_s"]:.1f}s', f'{res["tokens"]:,} tok']
    if res.get("iterations") is not None:
        parts.append(f'{res["iterations"]} iter · {res["llm_calls"]} calls')
    parts.append(html.escape(model))
    return " · ".join(parts)


def turn_html(q: str, res: dict, model: str) -> str:
    exhibits = "".join(_exhibit_html(i, p) for i, p in enumerate(res["passages"], 1)) or \
        '<div class="ex-empty">No passages retrieved.</div>'
    if res["answer"] is None:
        ans = '<div class="answer retrieval-only">Retrieval-only — generation is off. Source passages below.</div>'
    else:
        ans = f'<div class="answer">{answer_to_html(res["answer"])}</div>'
    return (
        f'<section class="qa"><div class="question"><span class="q-mark">Q</span>{html.escape(q)}</div>'
        f'<div class="sheet">{_spine_html(res["trace"])}'
        f'<div class="main">{ans}<div class="metrics">{_metrics_line(res, model)}</div>'
        f'<div class="exhibits"><div class="ex-h">Exhibits · retrieved passages</div>{exhibits}</div>'
        f'</div></div></section>'
    )


def letterhead_html(model: str, gen_ready: bool) -> str:
    status = (
        f'<span class="dot">●</span> generation live · {html.escape(model)}'
        if gen_ready else '<span class="off">●</span> generation offline · retrieval only'
    )
    return (
        '<div class="letterhead"><div class="lh-left"><span class="wordmark">Athena</span>'
        '<span class="tagline">Grounded answers from SEC 10-K filings — every figure traceable to its source.</span>'
        f'</div><div class="status">{status}<br>retrieval · BGE-M3 · local CPU</div></div>'
    )


def empty_state_html() -> str:
    items = "".join(f"<li>{html.escape(x)}</li>" for x in EXAMPLES)
    return (
        '<div class="empty"><div class="empty-h">Ask a question to begin.</div>'
        '<div class="empty-p">Athena reads eight annual filings and answers only from what it retrieves — '
        'with a citation for every figure and a visible trail of how it got there. Try:</div>'
        f'<ul>{items}</ul></div>'
    )


# --- answering --------------------------------------------------------------------------
def answer_question(q: str, mode: str, k: int, generate_on: bool, gen_ready: bool) -> dict:
    if mode == "agentic":
        r = agent_run(q)  # self-generates via the plan/retrieve/reason/critique loop
        toks = sum(u.get("total_tokens", 0) for u in r.get("usage", {}).values())
        return {"answer": r["answer"], "passages": r["passages"], "trace": r["trace"],
                "latency_s": r["latency_s"], "tokens": toks,
                "iterations": r["iterations"], "llm_calls": r["llm_calls"]}

    t0 = time.time()
    passages = RETRIEVERS[mode](q, k)
    trace = [f"retrieve: {mode} -> {len(passages)} passages"]
    answer, toks = None, 0
    if not passages:
        answer = REFUSAL
    elif generate_on and gen_ready:
        out = answer_from(q, passages)
        answer = out["answer"]
        toks = sum(u.get("total_tokens", 0) for u in out.get("usage", {}).values())
        trace.append(f"reason: drafted answer over {len(passages)} passages")
    return {"answer": answer, "passages": passages, "trace": trace,
            "latency_s": time.time() - t0, "tokens": toks, "iterations": None, "llm_calls": None}


def main() -> None:
    st.set_page_config(page_title="Athena — 10-K Q&A", page_icon="📄", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    try:
        ensure_llm_ready()
        gen_ready, gen_err = True, ""
    except Exception as exc:  # noqa: BLE001
        gen_ready, gen_err = False, str(exc)
    model = active_model()

    st.markdown(letterhead_html(model, gen_ready), unsafe_allow_html=True)

    with st.sidebar:
        st.markdown('<div class="ledger-h">Controls</div>', unsafe_allow_html=True)
        mode_key = st.selectbox("Answer mode", list(MODES), index=0)
        mode = MODES[mode_key]
        k = st.slider("Passages (k)", 1, 10, 5,
                      help="Applies to Dense / Hybrid / Reranked. Agentic manages its own.")
        generate_on = st.toggle("Generate answer", value=gen_ready, disabled=not gen_ready,
                                help="Off = show retrieved passages only (fast, no model call).")
        if not gen_ready:
            st.warning(f"Generation offline. {gen_err}")
        if mode == "rerank" and generate_on:
            st.caption("Reranked + local generation is memory-heavy on CPU. If it stalls, use Dense.")
        if mode == "agentic":
            st.caption("Agentic runs 3–7 local model calls; on CPU this can take a few minutes.")
        st.markdown(
            '<div class="ledger-corpus">Corpus<br>AAPL · MSFT · NVDA · AMZN<br>'
            'GOOGL · META · JPM · XOM<br>latest annual 10-K filings</div>',
            unsafe_allow_html=True,
        )

    st.session_state.setdefault("history", [])
    if not st.session_state.history:
        st.markdown(empty_state_html(), unsafe_allow_html=True)
    for turn in st.session_state.history:
        st.markdown(turn_html(turn["q"], turn["res"], turn["model"]), unsafe_allow_html=True)

    q = st.chat_input("Ask about Apple, Microsoft, NVIDIA, Amazon, Alphabet, Meta, JPMorgan, or ExxonMobil…")
    if q:
        if mode == "agentic" and not gen_ready:
            st.warning(f"Agentic mode needs the model running. {gen_err}")
            st.stop()
        spin = {
            "agentic": "Planning → retrieving → reasoning → critiquing (local model, may take minutes)…",
            "rerank": "Reranking on CPU (~60s)…",
        }.get(mode, f"Retrieving ({mode})…")
        with st.spinner(spin):
            try:
                res = answer_question(q, mode, k, generate_on, gen_ready)
            except DemoLimitReached as exc:
                # Cap hit mid-generation; retrieval is free, so keep passages live.
                passages = dense(q, k)
                res = {"answer": DEMO_LIMIT_MSG, "passages": passages,
                       "trace": [f"blocked: {exc}", f"retrieve: dense -> {len(passages)} passages (LLM capped)"],
                       "latency_s": 0.0, "tokens": 0, "iterations": None, "llm_calls": None}
            except Exception as exc:  # noqa: BLE001
                res = {"answer": f"⚠️ {exc}", "passages": [], "trace": [f"error: {exc}"],
                       "latency_s": 0.0, "tokens": 0, "iterations": None, "llm_calls": None}
        st.session_state.history.append({"q": q, "res": res, "model": model})
        st.markdown(turn_html(q, res, model), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
