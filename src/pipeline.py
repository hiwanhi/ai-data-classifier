"""Orchestration layer: read -> idempotent skip -> classify -> store / dead-letter.

A single failing record is isolated and never takes down the batch; returns a
readable run report.
"""
from __future__ import annotations

from .classifier import Classifier
from .config import settings
from .io_sources import read_records
from .llm import LLMClient
from .store import Store, content_hash


def run(input_path: str) -> dict:
    llm = LLMClient()
    classifier = Classifier(llm)
    store = Store(settings.db_path)

    processed = 0
    skipped = 0
    failed = 0

    for rec in read_records(input_path):
        rid = content_hash(rec["source"], rec["text"])

        # Idempotency: skip already-processed records, so reruns cost nothing
        if store.already_processed(rid):
            skipped += 1
            continue

        try:
            result = classifier.classify(rec["text"]).as_dict()
            store.save(rid, rec["source"], rec["text"], result)
            processed += 1
        except Exception as err:
            # Isolate single-record failures: write to dead-letter, keep going
            store.save_dead_letter(rid, rec["source"], rec["text"], str(err))
            failed += 1

    return {
        "processed": processed,
        "skipped_already_done": skipped,
        "failed": failed,
        "tokens_used": llm.cost.summary(),
        "db_path": settings.db_path,
    }
