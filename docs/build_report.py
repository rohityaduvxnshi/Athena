"""Generate the Athena project report as an official-format PDF (reportlab, no API).

Run from repo root:  python docs/build_report.py  ->  docs/Athena_Project_Report.pdf
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT = Path(__file__).resolve().parent / "Athena_Project_Report.pdf"

# --- palette ---------------------------------------------------------------
NAVY = colors.HexColor("#16243D")
ACCENT = colors.HexColor("#0E7C7B")
GREY = colors.HexColor("#5A6573")
LIGHT = colors.HexColor("#EEF2F7")
ROW = colors.HexColor("#F7F9FC")
GOOD = colors.HexColor("#1B7F4B")
WARN = colors.HexColor("#B26B00")

# --- styles ----------------------------------------------------------------
ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold",
                            fontSize=34, textColor=NAVY, spaceAfter=2, leading=38),
    "subtitle": ParagraphStyle("subtitle", parent=ss["Normal"], fontName="Helvetica",
                               fontSize=15, textColor=ACCENT, alignment=TA_CENTER, spaceAfter=4, leading=19),
    "cover_tag": ParagraphStyle("cover_tag", parent=ss["Normal"], fontName="Helvetica-Oblique",
                                fontSize=10.5, textColor=GREY, alignment=TA_CENTER, leading=15),
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold",
                         fontSize=15, textColor=NAVY, spaceBefore=16, spaceAfter=4, leading=18),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold",
                         fontSize=11.5, textColor=ACCENT, spaceBefore=9, spaceAfter=3, leading=14),
    "body": ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica",
                          fontSize=9.7, textColor=colors.HexColor("#1F2733"), alignment=TA_JUSTIFY,
                          leading=14.5, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", parent=ss["Normal"], fontName="Helvetica",
                            fontSize=9.7, textColor=colors.HexColor("#1F2733"), leading=14, spaceAfter=2),
    "cell": ParagraphStyle("cell", parent=ss["Normal"], fontName="Helvetica", fontSize=8.6,
                          textColor=colors.HexColor("#1F2733"), leading=11.5),
    "cellb": ParagraphStyle("cellb", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=8.6,
                           textColor=NAVY, leading=11.5),
    "cellh": ParagraphStyle("cellh", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=8.8,
                           textColor=colors.white, leading=11.5),
    "small": ParagraphStyle("small", parent=ss["Normal"], fontName="Helvetica", fontSize=8,
                           textColor=GREY, leading=11),
}


def h1(t):
    return [Paragraph(t, S["h1"]), HRFlowable(width="100%", thickness=0.8, color=LIGHT, spaceAfter=6)]


def h2(t):
    return Paragraph(t, S["h2"])


def body(t):
    return Paragraph(t, S["body"])


def bullets(items):
    return ListFlowable(
        [ListItem(Paragraph(x, S["bullet"]), leftIndent=10, value="•") for x in items],
        bulletType="bullet", start="•", leftIndent=12,
    )


def _c(t, style="cell"):
    return Paragraph(str(t), S[style])


def table(header, rows, col_widths, header_bg=NAVY, body_styles=None):
    data = [[_c(h, "cellh") for h in header]] + [
        [_c(c, (body_styles[ci] if body_styles else "cell")) for ci, c in enumerate(r)] for r in rows
    ]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, NAVY),
        ("GRID", (0, 1), (-1, -1), 0.4, colors.HexColor("#D8DEE8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW]),
    ]
    t.setStyle(TableStyle(style))
    return t


# --- page furniture --------------------------------------------------------
def _footer(canvas, doc, first=False):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(LIGHT)
    canvas.setLineWidth(0.6)
    canvas.line(20 * mm, 14 * mm, w - 20 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(20 * mm, 9.5 * mm, "Athena — Agentic RAG over SEC 10-K Filings")
    canvas.drawRightString(w - 20 * mm, 9.5 * mm, f"Page {doc.page}")
    if not first:
        canvas.setFont("Helvetica", 7.5)
        canvas.drawCentredString(w / 2, h - 12 * mm, "Project Report · Confidential draft")
    canvas.restoreState()


def _first(canvas, doc):
    _footer(canvas, doc, first=True)


def _later(canvas, doc):
    _footer(canvas, doc, first=False)


# --- content ---------------------------------------------------------------
def build():
    flow = []

    # ---- cover ----
    flow += [Spacer(1, 52 * mm)]
    flow += [Paragraph("ATHENA", S["title"])]
    flow += [Paragraph("Agentic RAG over SEC 10-K Filings", S["subtitle"])]
    flow += [Spacer(1, 4 * mm), HRFlowable(width="40%", thickness=1.2, color=ACCENT, hAlign="CENTER")]
    flow += [Spacer(1, 5 * mm)]
    flow += [Paragraph("Grounded, inline-cited competitive-intelligence Q&amp;A over annual reports, "
                       "built in measured layers — each layer must beat the previous on a RAGAS "
                       "eval set or it does not ship.", S["cover_tag"])]
    flow += [Spacer(1, 24 * mm)]
    meta = table(
        ["Field", "Detail"],
        [
            ["Project", "Athena — Agentic Retrieval-Augmented Generation (v1)"],
            ["Document", "Project Report — plan, architecture, results to date"],
            ["Date", "29 June 2026"],
            ["Status", "Phases 0–1 complete · 3–4 complete · 2/5/6/7 in progress or blocked on LLM API"],
            ["Environment", "Windows 11 · Python 3.12 · CPU-only · free-tier LLM"],
            ["Corpus", "8 large-cap SEC 10-K filings (FY2025–26)"],
        ],
        [38 * mm, 125 * mm],
        body_styles=["cellb", "cell"],
    )
    flow += [meta, PageBreak()]

    # ---- executive summary ----
    flow += h1("Executive Summary")
    flow += [body(
        "Athena answers complex questions over a hard, domain-specific corpus — SEC 10-K annual filings "
        "— with grounded, inline-cited answers, and proves quality with an evaluation harness rather than "
        "by eyeballing. The system is built in deliberate layers (baseline dense retrieval → hybrid → "
        "reranking → agentic loop), and every layer is kept only if it beats the previous one on a fixed "
        "evaluation set.")]
    flow += [body(
        "To date the full retrieval stack is built and measured entirely for free (no LLM calls). On a "
        "<b>53-question, individually source-verified</b> eval set, baseline dense retrieval reaches "
        "hit-rate@5 = 0.755. Hybrid retrieval did <b>not</b> improve on it and was dropped (documented "
        "honestly). Reranking initially appeared useless until a root-cause diagnostic showed the "
        "cross-encoder was truncating 42% of gold figures; fixing its context window lifted hit-rate to "
        "<b>0.830 (+7.5 points)</b> and table/figure retrieval by +9.6 points — the project's largest "
        "retrieval gain, at a documented CPU latency cost.")]
    flow += [body(
        "The grounded-generation half of the project — RAGAS faithfulness/relevancy metrics, the agentic "
        "loop, and live answer generation in the chat UI — is implemented and wired but currently blocked "
        "by free-tier LLM quota (Google cut the free Gemini allowance to ~20 requests/day/model). Resolving "
        "the LLM provider/budget is the single gate to the remaining phases; the chat UI and all retrieval "
        "metrics already run without it.")]

    # ---- objective & scope ----
    flow += h1("1. Objective &amp; Scope")
    flow += [h2("Objective")]
    flow += [body(
        "Demonstrate a credible, measured agentic-RAG system: ingest a hard corpus, retrieve precisely, "
        "generate answers grounded in retrieved passages with inline citations, and quantify quality with "
        "RAGAS plus retrieval metrics — then show that each added layer (hybrid, reranking, agentic) moves "
        "the numbers, reporting honestly where a layer does not help.")]
    flow += [h2("In scope (v1)")]
    flow += [bullets([
        "Baseline RAG: ingest → chunk → embed → dense retrieve → generate with inline citations.",
        "Evaluation harness (RAGAS + retrieval hit-rate / MRR / latency / cost), built early as the bar.",
        "Hybrid retrieval (dense + sparse) and a reranker over top-k candidates.",
        "Agentic loop (plan → retrieve → reason → critique → rewrite) with a hard iteration cap.",
        "Deployed chat UI with expandable citations.",
    ])]
    flow += [h2("Out of scope (deferred to v2)")]
    flow += [body("Multi-agent graphs, GraphRAG, fine-tuning, multi-corpus.")]

    # ---- architecture ----
    flow += h1("2. System Architecture")
    flow += [body("All components were chosen against current (2026) library behaviour and the CPU-only / "
                  "free-tier constraints, not from memory. The stack:")]
    flow += [table(
        ["Concern", "Choice", "Rationale / note"],
        [
            ["Corpus", "edgartools (SEC EDGAR)", "Clean markdown that preserves tables; requires a contact identity (User-Agent)."],
            ["Chunking", "MarkdownHeaderTextSplitter + char cap", "Header hierarchy as metadata. The quality lever — iterate here."],
            ["Embeddings", "BGE-M3 via FlagEmbedding (CPU)", "One model yields dense (1024-d) + sparse lexical vectors."],
            ["Vector store", "Chroma (persisted, cosine)", "Spec-named; clean Windows/Py3.12 install; we supply our own vectors."],
            ["Hybrid fusion", "In-code Reciprocal Rank Fusion (k=60)", "Explicit and explainable over dense + BGE-M3 sparse."],
            ["Reranker", "bge-reranker-v2-m3 via transformers", "Cross-encoder; FlagReranker broke on transformers 5.x (see §7)."],
            ["LLM (gen + judge)", "Google Gemini 2.5 Flash / Flash-Lite", "Free tier; one-line swap to Groq / Claude."],
            ["Evaluation", "RAGAS 0.4.3", "Gemini judge + BGE-M3 embeddings (no OpenAI dependency)."],
            ["Agentic loop", "LangGraph 1.2.x", "Conditional-edge loop with a hard iteration cap."],
            ["Chat UI", "Streamlit", "Expandable citations; retriever selectable."],
        ],
        [26 * mm, 52 * mm, 85 * mm],
        body_styles=["cellb", "cell", "cell"],
    )]
    flow += [Spacer(1, 3 * mm)]
    flow += [body("<b>Pipeline:</b> 8 filings &rarr; 2,321 chunks &rarr; BGE-M3 dense vectors in Chroma "
                  "(+ sparse weights on disk) &rarr; retrieve (dense / hybrid / reranked) &rarr; generate a "
                  "cited answer &rarr; evaluate.")]

    # ---- environment ----
    flow += h1("3. Environment &amp; Constraints")
    flow += [bullets([
        "<b>Hardware:</b> Windows 11, Intel i5-1135G7, 15.7 GB RAM, <b>no GPU</b> (Intel Iris Xe) — all models run on CPU (use_fp16=False).",
        "<b>Disk:</b> ~30 GB free; two BGE models (~4.6 GB) + venv land here — watched throughout.",
        "<b>LLM:</b> free tier only; the binding constraint is request quota, not capability (see §8).",
        "<b>Tooling:</b> Python 3.12.10, uv-managed virtualenv; run modules as <font face='Courier'>python -m src.&lt;module&gt;</font>.",
    ])]

    # ---- corpus & eval ----
    flow += h1("4. Corpus &amp; Evaluation Set")
    flow += [body(
        "Corpus: the latest 10-K for eight large-cap issuers across sectors — <b>AAPL, MSFT, NVDA, AMZN, "
        "GOOGL, META</b> (tech), <b>JPM</b> (bank), <b>XOM</b> (energy) — chosen for table density and "
        "cross-company multi-hop coverage. Ingestion yields 2,321 chunks.")]
    flow += [body(
        "Evaluation set: <b>53 questions</b> with known-correct answers, every figure verified against the "
        "source filing. Composition and verification:")]
    flow += [table(
        ["Category", "Count", "Example", "Verification"],
        [
            ["Single-fact", "24", "Microsoft R&amp;D expense FY2025 = $32,488M", "All gold figures grep-confirmed"],
            ["Table / figure", "21", "NVIDIA Data Center revenue = $193,737M", "in the source 10-K by an"],
            ["Multi-hop", "8", "Combined revenue of Apple + Microsoft", "independent 9-agent review"],
            ["Total", "53", "—", "53 / 53 correct, 0 wrong"],
        ],
        [30 * mm, 16 * mm, 72 * mm, 45 * mm],
        body_styles=["cellb", "cell", "cell", "cell"],
    )]

    # ---- phases ----
    flow += h1("5. Build Phases &amp; Status")
    flow += [table(
        ["Phase", "Description", "Status"],
        [
            ["0", "Setup, dependencies, corpus download", "Complete"],
            ["1", "Baseline RAG (dense retrieve + cited generation)", "Complete — 5-question gate passed"],
            ["2", "Eval harness (RAGAS + retrieval/latency/cost)", "Partial — retrieval metrics done; RAGAS LLM metrics blocked by quota"],
            ["3", "Hybrid retrieval (dense + sparse, RRF)", "Complete — no gain, dropped (documented)"],
            ["4", "Reranker (bge-reranker-v2-m3)", "Complete — +7.5 pts hit-rate (the win)"],
            ["5", "Agentic loop (LangGraph, capped)", "Pending — needs LLM API"],
            ["6", "Streamlit chat UI", "Built — retrieval live; generation pending LLM"],
            ["7", "Deployment (Hugging Face Spaces)", "Pending — after Phase 6 verified end-to-end"],
        ],
        [14 * mm, 92 * mm, 57 * mm],
        body_styles=["cellb", "cell", "cell"],
    )]

    # ---- results ----
    flow += h1("6. Results to Date")
    flow += [h2("Retrieval metrics (measured free, no LLM)")]
    flow += [table(
        ["Layer", "Hit@5", "MRR", "Single-fact", "Table/fig", "Multi-hop", "Latency/q"],
        [
            ["Baseline (dense)", "0.755", "0.577", "0.792", "0.714", "0.750", "0.9 s"],
            ["Hybrid (RRF)", "0.736", "0.574", "0.792", "0.667", "0.750", "1.0 s"],
            ["Reranker @512", "0.755", "0.525", "0.792", "0.714", "0.750", "36 s"],
            ["Reranker @1024", "0.830", "0.632", "0.875", "0.810", "0.750", "63 s"],
        ],
        [34 * mm, 16 * mm, 16 * mm, 22 * mm, 20 * mm, 20 * mm, 19 * mm],
        body_styles=["cellb", "cell", "cell", "cell", "cell", "cell", "cell"],
    )]
    flow += [Spacer(1, 3 * mm)]
    flow += [h2("Findings (measured and root-caused, not eyeballed)")]
    flow += [bullets([
        "<b>Hybrid did not beat dense</b> (–0.019 hit-rate). Equal-weight RRF let lexical noise dilute strong dense matches — dropped, per the 'keep only if it improves' rule.",
        "<b>Reranking is the win, but only with full chunk visibility.</b> At the default 512-token window it looked useless (no gain, 40× slower) because chunks average 2,460 chars and 42% of gold figures sit beyond 512 tokens — the cross-encoder scored them blind. Raising the window to 1,024 tokens lifted hit-rate 0.755 → 0.830 and table/figure 0.714 → 0.810.",
        "<b>Latency trade-off, reported honestly:</b> reranking costs ~63 s/query on CPU vs 0.9 s for dense — so dense is the interactive default and reranking is the accuracy-max configuration.",
        "<b>Headroom remains:</b> dense recall@20 = 0.906 vs hit@5 = 0.755, so ~8 points sit in questions the candidate pool misses — the target for a future chunking iteration.",
    ])]

    # ---- decisions ----
    flow += h1("7. Key Engineering Decisions &amp; Issues Resolved")
    flow += [bullets([
        "<b>Gemini 2.5, not 2.0.</b> Gemini 2.0 models were shut down on 1 June 2026; the system targets gemini-2.5-flash (generation) and gemini-2.5-flash-lite (eval judge).",
        "<b>Chroma + in-code RRF, not Qdrant.</b> A research agent recommended Qdrant; we kept the spec's Chroma and an explicit in-code RRF so the fusion is transparent and explainable.",
        "<b>RAGAS 0.4.3 import shim.</b> RAGAS references a removed langchain_community VertexAI module; a small stub at import time keeps it working with the current langchain.",
        "<b>Reranker compatibility fix.</b> FlagEmbedding's FlagReranker crashes on transformers 5.x (a removed tokenizer method); re-implemented the same bge-reranker-v2-m3 cross-encoder directly via transformers (AutoModelForSequenceClassification + sigmoid).",
        "<b>Reranker truncation root-cause.</b> A diagnostic (gold-figure position + candidate-pool recall) turned an apparent 'reranking doesn't help' into the project's biggest retrieval gain by widening the reranker context window.",
        "<b>Eval-set integrity.</b> All 53 reference figures were re-verified against source filings by an independent 9-agent adversarial review (53/53 correct).",
    ])]

    # ---- blockers ----
    flow += h1("8. Current Status &amp; Blocker")
    flow += [body(
        "<b>Single blocker:</b> the LLM provider/budget. Google reduced the free Gemini allowance to roughly "
        "<b>20 requests per day per model</b>, while a full RAGAS run over 53 questions needs ~300+ judge "
        "calls. This blocks the LLM-judged metrics (faithfulness, answer relevancy, context precision/recall), "
        "the agentic loop, live generation in the UI, and the deployment demo. Retrieval metrics and the UI's "
        "retrieval view are unaffected and already work.")]
    flow += [body("<b>Options under evaluation:</b> (a) enable pay-as-you-go on the Gemini key "
                  "(~$1 total for the whole project; cleanest); (b) a free Groq key (higher request limits, "
                  "token/day caps); (c) Claude API (highest quality, ~$15–100 depending on model/tier). "
                  "Token usage is tracked from day one so cost stays visible regardless of choice.")]

    # ---- risks ----
    flow += h1("9. Risks &amp; Mitigations")
    flow += [table(
        ["Risk", "Mitigation"],
        [
            ["Free-tier LLM quota stalls evaluation", "Throttle + LLM cache + Flash-Lite; resolve via small paid budget or Groq; retrieval gains measured free."],
            ["CPU-only latency (reranking ~63 s/q)", "Dense is the interactive default; reranking reserved for accuracy-max / offline eval."],
            ["Naive chunking splits financial tables", "Header-aware chunking; reranker window widened; chunking iteration planned against recall headroom."],
            ["Library API drift (RAGAS / transformers)", "Pinned versions; shims documented in project context; reranker re-implemented on stable APIs."],
            ["Disk pressure (~30 GB)", "Track usage; models cached once; indices are small."],
        ],
        [62 * mm, 101 * mm],
        body_styles=["cellb", "cell"],
    )]

    # ---- roadmap ----
    flow += h1("10. Roadmap / Next Steps")
    flow += [bullets([
        "<b>Resolve LLM provider</b> (pay-as-you-go Gemini / Groq / Claude) — unblocks everything below.",
        "<b>Complete Phase 2:</b> full RAGAS over the 53-question set; record baseline faithfulness / relevancy / context precision / recall.",
        "<b>Phase 5 — agentic loop:</b> LangGraph plan → retrieve → reason → critique → rewrite, capped; target the multi-hop weakness (e.g. cross-company comparisons).",
        "<b>Optional chunking iteration:</b> smaller / table-aware chunks to lift the recall ceiling and table/figure MRR.",
        "<b>Phase 6/7:</b> finalise the chat UI (visual design via Claude) and deploy to Hugging Face Spaces with a live link.",
    ])]

    # ---- appendices ----
    flow += [PageBreak()]
    flow += h1("Appendix A — Repository Layout")
    repo = (
        "data/corpus/   8 filings (.md) + manifest.json + sparse_weights.jsonl   (gitignored)\n"
        "data/chroma/   persisted Chroma dense index                              (gitignored)\n"
        "eval/          questions.jsonl (53 Q) + run_eval.py + results/\n"
        "src/config.py        paths, model IDs, keys, chunk/retrieval knobs\n"
        "src/download_corpus.py  edgartools -> data/corpus\n"
        "src/ingest.py        load + table-aware chunking\n"
        "src/embed.py         BGE-M3 dense+sparse -> Chroma + sparse_weights.jsonl\n"
        "src/retrieve.py      dense() / hybrid() / rerank()\n"
        "src/embeddings.py    BGE-M3 LangChain adapter (for RAGAS)\n"
        "src/llm.py           Gemini client + token tracking\n"
        "src/generate.py      answer + inline [n] citations\n"
        "src/agent.py         LangGraph loop            (Phase 5)\n"
        "app/chat.py          Streamlit UI              (Phase 6)\n"
        "docs/SRS.md          requirements   ·   CLAUDE.md   project context + build log"
    )
    flow += [Paragraph(repo.replace("\n", "<br/>"),
                       ParagraphStyle("mono", parent=ss["Normal"], fontName="Courier", fontSize=8,
                                      textColor=colors.HexColor("#1F2733"), leading=11.6,
                                      backColor=LIGHT, borderPadding=8, leftIndent=2))]

    flow += h1("Appendix B — Installed Versions (verified)")
    flow += [table(
        ["Package", "Version", "Package", "Version"],
        [
            ["python", "3.12.10", "chromadb", "1.5.9"],
            ["torch", "2.12.1+cpu", "edgartools", "5.40.0"],
            ["transformers", "5.12.1", "ragas", "0.4.3"],
            ["FlagEmbedding", "1.4.0", "langgraph", "1.2.6"],
            ["sentence-transformers", "5.6.0", "langchain", "1.3.11"],
            ["langchain-google-genai", "4.2.6", "streamlit", "1.58.0"],
        ],
        [42 * mm, 28 * mm, 42 * mm, 28 * mm],
        body_styles=["cellb", "cell", "cellb", "cell"],
    )]

    flow += h1("Appendix C — Key Commands")
    cmds = (
        "uv venv &amp;&amp; uv pip install torch --index-url .../cpu &amp;&amp; uv pip install -r requirements.txt\n"
        "python -m src.download_corpus      # fetch 10-Ks\n"
        "python -m src.embed                # BGE-M3 -> Chroma (one-time, ~90 min CPU)\n"
        "python -m src.retrieve --mode rerank \"query\"        # local retrieval, no API\n"
        "python -m eval.run_eval --retrieval-only --label rerank   # free retrieval metrics\n"
        "python -m eval.run_eval --label baseline           # full RAGAS (needs LLM key)\n"
        "streamlit run app/chat.py          # chat UI"
    )
    flow += [Paragraph(cmds.replace("\n", "<br/>"),
                       ParagraphStyle("mono2", parent=ss["Normal"], fontName="Courier", fontSize=8,
                                      textColor=colors.HexColor("#1F2733"), leading=11.6,
                                      backColor=LIGHT, borderPadding=8, leftIndent=2))]
    flow += [Spacer(1, 6 * mm)]
    flow += [Paragraph("Generated from docs/build_report.py · figures reflect measured results as of "
                       "29 June 2026.", S["small"])]

    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm, topMargin=20 * mm, bottomMargin=20 * mm,
        title="Athena — Project Report", author="Athena project",
    )
    doc.build(flow, onFirstPage=_first, onLaterPages=_later)
    print(f"Wrote {OUT}  ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()
