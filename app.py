"""Command-line entry point.

Usage:
    python app.py process sample_data/emails.csv   # process a file
    python app.py stats                            # show stats
    python app.py export results.csv               # export classified results to CSV
"""
from __future__ import annotations

import argparse
import csv
import json
import sys


def cmd_process(args: argparse.Namespace) -> None:
    from src.pipeline import run

    report = run(args.input)
    print("Done:")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_stats(_: argparse.Namespace) -> None:
    from src.config import settings
    from src.store import Store

    store = Store(settings.db_path)
    print(json.dumps(store.stats(), ensure_ascii=False, indent=2))


def cmd_export(args: argparse.Namespace) -> None:
    from src.config import settings
    from src.store import Store

    store = Store(settings.db_path)
    rows = store.export_rows()
    if not rows:
        print("Nothing to export; run 'process' first.")
        return
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} rows to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI data classification + storage pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_proc = sub.add_parser("process", help="process an input file (CSV/JSONL)")
    p_proc.add_argument("input", help="input file path")
    p_proc.set_defaults(func=cmd_process)

    p_stats = sub.add_parser("stats", help="show stats")
    p_stats.set_defaults(func=cmd_stats)

    p_export = sub.add_parser("export", help="export classified results to CSV")
    p_export.add_argument("output", help="output CSV path")
    p_export.set_defaults(func=cmd_export)

    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
