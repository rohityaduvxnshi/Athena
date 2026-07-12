"""Download the latest 10-K for each configured ticker from SEC EDGAR.

Uses `edgartools`, which yields boilerplate-stripped markdown that preserves
tables (ideal for downstream chunking). SEC requires a contact identity in the
User-Agent header (set via SEC_IDENTITY); a missing/generic UA returns HTTP 403.

Run from the repo root:  python -m src.download_corpus
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edgar import Company, set_identity  # noqa: E402

from src.config import CORPUS_DIR, SEC_IDENTITY, TICKERS  # noqa: E402


def fetch_one(ticker: str):
    """Return (filing, text) for a ticker's latest 10-K, preferring markdown."""
    filing = Company(ticker).get_filings(form="10-K").latest()
    text = None
    for method in ("markdown", "text"):
        fn = getattr(filing, method, None)
        if callable(fn):
            try:
                candidate = fn()
                if candidate and candidate.strip():
                    text = candidate
                    break
            except Exception as exc:  # noqa: BLE001
                print(f"  [{ticker}] {method}() failed: {exc}")
    if not text:
        raise RuntimeError(f"could not extract text for {ticker}")
    return filing, text


def main() -> None:
    set_identity(SEC_IDENTITY)
    print(f"SEC identity: {SEC_IDENTITY}")
    new_meta: list[dict] = []

    for ticker in TICKERS:
        out = CORPUS_DIR / f"{ticker}.md"
        if out.exists() and out.stat().st_size > 1000:
            print(f"[{ticker}] already present ({out.stat().st_size:,} bytes) — skipping")
            continue

        print(f"[{ticker}] fetching latest 10-K ...")
        try:
            filing, text = fetch_one(ticker)
        except Exception as exc:  # noqa: BLE001
            print(f"[{ticker}] ERROR: {exc}")
            continue

        out.write_text(text, encoding="utf-8")
        meta = {
            "ticker": ticker,
            "company": str(getattr(filing, "company", "") or ""),
            "form": str(getattr(filing, "form", "10-K")),
            "filing_date": str(getattr(filing, "filing_date", "")),
            "accession_no": str(
                getattr(filing, "accession_no", getattr(filing, "accession_number", ""))
            ),
            "chars": len(text),
            "file": out.name,
        }
        new_meta.append(meta)
        print(f"[{ticker}] saved {len(text):,} chars  (filed {meta['filing_date']})")
        time.sleep(0.5)  # be polite (SEC limit: 10 req/s)

    # Merge into manifest.json (idempotent across reruns).
    man_path = CORPUS_DIR / "manifest.json"
    by_ticker: dict[str, dict] = {}
    if man_path.exists():
        for m in json.loads(man_path.read_text(encoding="utf-8")):
            by_ticker[m["ticker"]] = m
    for m in new_meta:
        by_ticker[m["ticker"]] = m
    man_path.write_text(json.dumps(list(by_ticker.values()), indent=2), encoding="utf-8")

    print(f"\nCorpus dir: {CORPUS_DIR}")
    print(f"Manifest:   {man_path}  ({len(by_ticker)} filings recorded)")


if __name__ == "__main__":
    main()
