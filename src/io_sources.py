"""输入源读取：支持 CSV 与 JSONL。

每条记录规整成 {"source": ..., "text": ...} 的统一结构，
下游 pipeline 不关心数据从哪来——方便以后接 IMAP 邮箱、API、消息队列等新源。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterator


def _pick_text(row: dict) -> str:
    """从一行里挑出要分类的文本：优先常见字段，否则拼接全部值。"""
    for key in ("text", "body", "message", "content", "description"):
        if row.get(key):
            return str(row[key])
    # 没有约定字段就把所有值拼起来（容错）
    return " ".join(str(v) for v in row.values() if v)


def read_records(path: str) -> Iterator[dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"输入文件不存在：{path}")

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
        raise ValueError(f"不支持的文件类型：{suffix}（支持 .csv / .jsonl）")
