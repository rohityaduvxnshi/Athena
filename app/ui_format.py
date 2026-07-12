"""Pure formatting helpers for the Athena UI — no Streamlit import, so they're unit-testable.

The UI renders answers + the provenance spine as HTML (st.markdown(unsafe_allow_html=True)),
so any raw LLM text must be HTML-escaped before injection. These two functions own that.

Self-check:  python app/ui_format.py
"""
from __future__ import annotations

import html
import re

_CITE = re.compile(r"\[(\d+)\]")
_BOLD = re.compile(r"\*\*(.+?)\*\*")

# Trace-line label -> spine node (title, state). state drives the node colour in CSS:
# ink = normal step, ok = sufficient (viridian), retry/warn = amber.
_STEP_TITLE = {
    "plan": "Plan",
    "retrieve": "Retrieve",
    "reason": "Reason",
    "answer": "Answer",
    "critique": "Critique",
    "no_context": "No context",
    "error": "Error",
}


def answer_to_html(answer: str) -> str:
    """Escape LLM answer text, then render **bold**, [n] citation chips (linking to #ex-n),
    and paragraph/line breaks. Escaping first means '&' in 'R&D' or a stray '<' can't break
    the page. Citation markers that aren't [digit] (e.g. '[1, 2]') fall through as plain text."""
    safe = html.escape(answer)
    safe = _BOLD.sub(r"<strong>\1</strong>", safe)
    safe = _CITE.sub(lambda m: f'<a class="cite" href="#ex-{m.group(1)}">{m.group(1)}</a>', safe)
    safe = safe.replace("\n\n", "</p><p>").replace("\n", "<br>")
    return f"<p>{safe}</p>"


def spine_step(line: str) -> tuple[str, str, str]:
    """Map one agent trace line ('critique: sufficient=False iter=2 ...') to (title, detail, state)."""
    label, _, detail = line.partition(":")
    label = label.strip().lower()
    title = _STEP_TITLE.get(label, label.replace("_", " ").title() or "Step")
    state = "ink"
    if label == "critique":
        state = "retry" if "sufficient=false" in line.lower() else "ok"
    elif label in ("no_context", "error") or label.startswith("aborted"):
        state = "warn"
    return title, detail.strip(), state


if __name__ == "__main__":
    a = answer_to_html("Apple **grew** to $416,161M [1].\n\nMeta lagged [2][3].")
    assert "<strong>grew</strong>" in a
    assert '<a class="cite" href="#ex-1">1</a>' in a
    assert '<a class="cite" href="#ex-2">2</a><a class="cite" href="#ex-3">3</a>' in a
    assert "</p><p>" in a
    assert answer_to_html("R&D up [1]").count("&amp;") == 1          # escaped, not doubled
    assert answer_to_html("no cites here") == "<p>no cites here</p>"

    assert spine_step("plan: 2 sub-queries")[2] == "ink"
    assert spine_step("critique: sufficient=False iter=2")[2] == "retry"
    assert spine_step("critique: sufficient=True iter=1")[2] == "ok"
    assert spine_step("no_context: retrieval empty")[2] == "warn"
    assert spine_step("retrieve: dense -> 5 passages") == ("Retrieve", "dense -> 5 passages", "ink")
    print("ui_format self-check OK")
