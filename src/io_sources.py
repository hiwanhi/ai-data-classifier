"""Input source reader: supports CSV and JSONL.

Each record is normalized to a uniform {"source": ..., "text": ...} shape, so the
downstream pipeline doesn't care where the data came from -- making it easy to add
new sources later (IMAP inbox, an API, a message queue, etc.).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterator


def _pick_text(row: dict) -> str:
    """Pick the text to classify from a row: prefer common fields, otherwise
    concatenate all values."""
    for key in ("text", "body", "message", "content", "description"):
        if row.get(key):
            return str(row[key])
    # No known field, so concatenate all values (best-effort fallback)
    return " ".join(str(v) for v in row.values() if v)


def read_records(path: str) -> Iterator[dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = p.suffix.lower()
    if suffix == ".csv":
        with p.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                text = _pick_text(row)
                if text.strip():
                    yield {"source": p.name, "text": text}
    elif suffix in {".jsonl", ".ndjson"}:
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                text = _pick_text(row)
                if text.strip():
                    yield {"source": p.name, "text": text}
    else:
        raise ValueError(f"Unsupported file type: {suffix} (supported: .csv / .jsonl)")
