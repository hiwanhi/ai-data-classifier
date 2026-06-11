# AI Data Classifier — Auto-Triage Emails / Tickets / Leads into a Database

Feed in a CSV/JSONL of messages (support emails, tickets, leads) and the pipeline
uses an LLM to **classify and extract structured fields**, then writes clean,
queryable rows into SQLite. Built as a **production automation**, not a one-off
script: idempotent reruns, per-record error isolation, a dead-letter table, cost
controls, and a clean CLI + HTTP API.

> Turn an inbox full of unstructured text into a structured, prioritized worklist —
> automatically.

---

## Why this exists (the problem)

Teams waste hours every day manually reading, tagging, and routing incoming
messages. A naive "just call the LLM in a loop" script breaks in production:

- It **re-processes** the same data (and pays for it) every time it runs.
- One bad record **crashes the whole batch**.
- The model sometimes returns prose instead of usable structured data.
- Costs are **unbounded**.

This project fixes all four:

| Problem | Solution |
|---------|----------|
| Re-processing & duplicate cost | **Idempotent** writes keyed by content hash + result cache |
| One bad row kills the batch | **Per-record isolation** → failures go to a `dead_letters` table |
| Unstructured model output | **Forced JSON** output + local schema validation/coercion |
| Runaway cost | **Token budget gate**, input truncation, response cache |

## What it extracts

For each message it produces a structured record:

```json
{
  "category": "Billing",
  "priority": "high",
  "sentiment": "negative",
  "needs_human": true,
  "summary": "Customer was double-charged for the Team plan and wants a refund.",
  "suggested_action": "Issue refund for the duplicate charge and confirm with the customer."
}
```

Categories are **configurable** per business via `.env` (`CATEGORIES=...`).

## Tech

- **Python 3.11+**
- **OpenAI** chat with JSON mode (`gpt-4o-mini`)
- **SQLite** for idempotent storage + dead-letter queue
- **FastAPI + Uvicorn** for the HTTP API
- Works with any **OpenAI-compatible gateway** via `OPENAI_BASE_URL`

## Architecture

```
CSV / JSONL ──► read records ──► content hash
                                    │ already processed? ── yes ─► skip (zero cost)
                                    │ no
                                    ▼
                        LLM classify (forced JSON + validate)
                                    │ ok ─► classified table
                                    │ error ─► dead_letters table
                                    ▼
                          stats / export / API
```

| File | Responsibility |
|------|----------------|
| `src/config.py` | Env-driven settings (categories, budgets, paths) |
| `src/llm.py` | OpenAI wrapper: JSON output, retry, cost tracking, cache |
| `src/classifier.py` | Prompt + schema validation/coercion |
| `src/store.py` | SQLite: idempotent save, dead-letter, stats, export |
| `src/io_sources.py` | Read CSV / JSONL into a uniform shape |
| `src/pipeline.py` | Orchestrate read → classify → store |
| `app.py` | CLI (`process` / `stats` / `export`) |
| `api.py` | FastAPI service (`/classify`, `/health`) |

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Configure
cp .env.example .env          # put your OPENAI_API_KEY in .env

# 3. Process the sample inbox
python app.py process sample_data/emails.csv

# 4. See the breakdown
python app.py stats

# 5. Export the structured results
python app.py export results.csv
```

Run it twice — the second run reports everything as `skipped_already_done`,
proving the idempotency (no duplicate rows, no duplicate cost).

### Run as an API

```bash
uvicorn api:app --reload
```

```bash
curl -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "I was charged twice this month, please refund me!"}'
```

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `CATEGORIES` | `Sales,Support,Billing,Spam,Other` | Your business categories |
| `CHAT_MODEL` | `gpt-4o-mini` | Classification model |
| `BATCH_SIZE` | `20` | Batch size |
| `TOKEN_BUDGET` | `200000` | Hard stop to prevent surprise bills |
| `MAX_INPUT_CHARS` | `4000` | Per-message truncation (cost control) |

## Production notes

- **New input sources** (IMAP inbox, a CRM API, a queue) plug into `io_sources.py`
  without touching the rest of the pipeline.
- **Reprocessing is safe**: idempotency keys mean you can rerun anytime.
- **Failures are recoverable**: inspect `dead_letters` and re-run after fixing.

## License

MIT — free to use and adapt.
