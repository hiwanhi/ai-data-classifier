"""命令行入口。

用法：
    python app.py process sample_data/emails.csv   # 处理一个文件
    python app.py stats                            # 查看统计
    python app.py export results.csv               # 导出已分类结果为 CSV
"""
from __future__ import annotations

import argparse
import csv
import json
import sys


def cmd_process(args: argparse.Namespace) -> None:
    from src.pipeline import run

    report = run(args.input)
    print("处理完成：")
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
        print("没有可导出的数据，请先 process。")
        return
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"已导出 {len(rows)} 条到 {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI 数据分类入库管道")
    sub = parser.add_subparsers(dest="command", required=True)

    p_proc = sub.add_parser("process", help="处理输入文件（CSV/JSONL）")
    p_proc.add_argument("input", help="输入文件路径")
    p_proc.set_defaults(func=cmd_process)

    p_stats = sub.add_parser("stats", help="查看统计")
    p_stats.set_defaults(func=cmd_stats)

    p_export = sub.add_parser("export", help="导出已分类结果为 CSV")
    p_export.add_argument("output", help="输出 CSV 路径")
    p_export.set_defaults(func=cmd_export)

    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as err:
        print(f"错误：{err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
