"""LLM client + token-usage tracking, with a switchable backend.

  LLM_BACKEND=gemini  -> ChatGoogleGenerativeAI (free tier, 20 req/day/model cap)
  LLM_BACKEND=ollama  -> local Ollama model over its REST API (free + unlimited, CPU here)

Both return the SAME shape from complete():  {"text": str, "usage": {model: {input_tokens,
output_tokens, total_tokens}}}  so generate.py / agent.py / run_eval.py need no changes.
The Ollama path uses only the stdlib (urllib) — no extra dependency.

Run from repo root (smoke test):  python -m src.llm
  (honors LLM_BACKEND; e.g.  LLM_BACKEND=ollama python -m src.llm)
"""
from __future__ import annotations

import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    GEN_MODEL,
    LLM_BACKEND,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT,
    require_google_key,
)

_llm_cache: dict = {}


# --- Demo cost guard -------------------------------------------------------
# Bounds Gemini spend on the public deploy. Caps come from config (0 = disabled,
# so local dev / CLI / eval are never affected). Enforced at the Gemini chokepoint
# below, so single-shot calls AND the agent's 3-7 calls/question each count once.
class DemoLimitReached(RuntimeError):
    def __init__(self, scope: str):
        super().__init__(f"Demo {scope} LLM limit reached.")
        self.scope = scope


_daily = {"date": date.today(), "count": 0}  # process-global: survives Streamlit reruns


def _enforce_caps() -> None:
    from src.config import ATHENA_DAILY_LLM_CAP, ATHENA_SESSION_LLM_CAP

    if not (ATHENA_DAILY_LLM_CAP or ATHENA_SESSION_LLM_CAP):
        return  # disabled -> local dev / CLI / eval unaffected
    if _daily["date"] != date.today():
        _daily["date"], _daily["count"] = date.today(), 0
    try:  # per-session counter; absent outside a Streamlit runtime (CLI/eval/tests)
        import streamlit as st

        sess = st.session_state
        sess_n = sess.get("_llm_calls", 0)
    except Exception:  # noqa: BLE001
        sess, sess_n = None, 0
    if ATHENA_DAILY_LLM_CAP and _daily["count"] >= ATHENA_DAILY_LLM_CAP:
        raise DemoLimitReached("daily")
    if ATHENA_SESSION_LLM_CAP and sess_n >= ATHENA_SESSION_LLM_CAP:
        raise DemoLimitReached("session")
    _daily["count"] += 1
    if sess is not None:
        sess["_llm_calls"] = sess_n + 1


# --- Gemini backend --------------------------------------------------------
def get_llm(model: str | None = None, temperature: float = 0.0):
    """Cached ChatGoogleGenerativeAI (Gemini backend only)."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    name = model or GEN_MODEL
    key = f"{name}@{temperature}"
    if key not in _llm_cache:
        _llm_cache[key] = ChatGoogleGenerativeAI(
            model=name, temperature=temperature, google_api_key=require_google_key()
        )
    return _llm_cache[key]


def _gemini_complete(prompt: str, model: str | None, temperature: float) -> dict:
    from langchain_core.callbacks import get_usage_metadata_callback

    _enforce_caps()  # bound public demo spend (no-op when caps are 0)
    llm = get_llm(model, temperature)
    with get_usage_metadata_callback() as cb:
        msg = llm.invoke(prompt)
    return {"text": msg.content, "usage": dict(cb.usage_metadata)}


# --- Ollama backend (local, stdlib only) -----------------------------------
def _ollama_complete(prompt: str, model: str | None, temperature: float, attempts: int = 3) -> dict:
    name = model or OLLAMA_MODEL
    payload = json.dumps(
        {
            "model": name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": temperature},
        }
    ).encode("utf-8")
    url = OLLAMA_BASE_URL.rstrip("/") + "/api/chat"

    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as resp:
                data = json.loads(resp.read())
            inp = int(data.get("prompt_eval_count", 0) or 0)
            out = int(data.get("eval_count", 0) or 0)
            # Key usage by the real model name so multi-model accounting matches the Gemini path.
            return {
                "text": data["message"]["content"],
                "usage": {name: {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}},
            }
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, OSError) as exc:
            # Ollama can drop the first connection while cold-loading a model; back off and retry.
            last_err = exc
            if attempt < attempts - 1:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Ollama request to {url} (model={name}) failed after {attempts} attempts: {last_err}")


# --- Public API ------------------------------------------------------------
def complete(prompt: str, model: str | None = None, temperature: float = 0.0) -> dict:
    """Single completion -> {text, usage}. Dispatches on LLM_BACKEND."""
    if LLM_BACKEND == "ollama":
        return _ollama_complete(prompt, model, temperature)
    return _gemini_complete(prompt, model, temperature)


def ensure_llm_ready() -> None:
    """Fail fast with a clear message if the configured backend can't serve requests."""
    if LLM_BACKEND == "ollama":
        try:
            urllib.request.urlopen(OLLAMA_BASE_URL.rstrip("/") + "/api/tags", timeout=5).read()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"LLM_BACKEND=ollama but Ollama isn't reachable at {OLLAMA_BASE_URL} ({exc}). "
                f"Start it (`ollama serve`) and pull the model (`ollama pull {OLLAMA_MODEL}`)."
            ) from exc
    else:
        require_google_key()


def active_model() -> str:
    return OLLAMA_MODEL if LLM_BACKEND == "ollama" else GEN_MODEL


def _selfcheck() -> None:
    """$0 check of the demo cost guard (no backend call)."""
    import src.config as cfg

    saved = (cfg.ATHENA_DAILY_LLM_CAP, cfg.ATHENA_SESSION_LLM_CAP, dict(_daily))
    try:
        cfg.ATHENA_SESSION_LLM_CAP, cfg.ATHENA_DAILY_LLM_CAP = 0, 2
        _daily["date"], _daily["count"] = date.today(), 0
        _enforce_caps()
        _enforce_caps()  # first two allowed
        try:
            _enforce_caps()  # third must trip
        except DemoLimitReached as e:
            assert e.scope == "daily", e.scope
        else:
            raise AssertionError("daily cap not enforced")
        cfg.ATHENA_DAILY_LLM_CAP = 0  # both 0 -> disabled
        _daily["count"] = 10**9
        _enforce_caps()  # must be a no-op
    finally:
        cfg.ATHENA_DAILY_LLM_CAP, cfg.ATHENA_SESSION_LLM_CAP = saved[0], saved[1]
        _daily.update(saved[2])
    print("cost-guard ok")


if __name__ == "__main__":
    _selfcheck()
    print(f"backend={LLM_BACKEND} model={active_model()}")
    result = complete("Reply with exactly: Athena online.")
    print(result["text"])
    print("usage:", result["usage"])
