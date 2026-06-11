"""编排层：读取 -> 幂等跳过 -> 分类 -> 入库 / 失败进死信。

单条记录出错被隔离，绝不拖垮整批；返回一份可读的运行报告。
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

        # 幂等：已处理过的直接跳过，重复跑零成本
        if store.already_processed(rid):
            skipped += 1
            continue

        try:
            result = classifier.classify(rec["text"]).as_dict()
            store.save(rid, rec["source"], rec["text"], result)
            processed += 1
        except Exception as err:
            # 单条失败隔离：落死信表，继续处理后面的
            store.save_dead_letter(rid, rec["source"], rec["text"], str(err))
            failed += 1

    return {
        "processed": processed,
        "skipped_already_done": skipped,
        "failed": failed,
        "tokens_used": llm.cost.summary(),
        "db_path": settings.db_path,
    }
