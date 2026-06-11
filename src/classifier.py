"""分类逻辑：构造 prompt、调用 LLM、校验并规整输出字段。

输出固定 schema，便于直接入库与下游消费：
    category      —— 必须是配置里允许的类目之一（越界自动归 Other）
    priority      —— low / medium / high / urgent
    sentiment     —— positive / neutral / negative
    needs_human   —— 是否需要人工介入（bool）
    summary       —— 一句话摘要
    suggested_action —— 建议的下一步动作
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import settings
from .llm import LLMClient

PRIORITIES = {"low", "medium", "high", "urgent"}
SENTIMENTS = {"positive", "neutral", "negative"}


def _build_system_prompt() -> str:
    cats = ", ".join(settings.categories)
    return (
        "You are a precise data-classification engine for an operations team. "
        "Read the input message and return ONLY a JSON object with these keys: "
        f"category (one of: {cats}), "
        "priority (one of: low, medium, high, urgent), "
        "sentiment (one of: positive, neutral, negative), "
        "needs_human (boolean), "
        "summary (a one-sentence summary), "
        "suggested_action (a short next step). "
        "Base every field strictly on the message content. Do not add extra keys."
    )


# schema 签名用于缓存键：类目变了，缓存自然失效，避免读到旧口径结果
SCHEMA_SIG = "v1:" + ",".join(settings.categories)


@dataclass
class Classification:
    category: str
    priority: str
    sentiment: str
    needs_human: bool
    summary: str
    suggested_action: str

    def as_dict(self) -> dict:
        return {
            "category": self.category,
            "priority": self.priority,
            "sentiment": self.sentiment,
            "needs_human": self.needs_human,
            "summary": self.summary,
            "suggested_action": self.suggested_action,
        }


def _coerce(data: dict) -> Classification:
    """把模型输出规整到合法取值，越界值回退到安全默认，保证入库数据干净。"""
    category = str(data.get("category", "Other")).strip()
    if category not in settings.categories:
        category = "Other" if "Other" in settings.categories else settings.categories[-1]

    priority = str(data.get("priority", "medium")).strip().lower()
    if priority not in PRIORITIES:
        priority = "medium"

    sentiment = str(data.get("sentiment", "neutral")).strip().lower()
    if sentiment not in SENTIMENTS:
        sentiment = "neutral"

    needs_human = bool(data.get("needs_human", False))
    summary = str(data.get("summary", "")).strip()[:500]
    suggested_action = str(data.get("suggested_action", "")).strip()[:500]

    return Classification(
        category=category,
        priority=priority,
        sentiment=sentiment,
        needs_human=needs_human,
        summary=summary,
        suggested_action=suggested_action,
    )


class Classifier:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()
        self.system = _build_system_prompt()

    def classify(self, text: str) -> Classification:
        text = (text or "").strip()
        if not text:
            raise ValueError("输入文本为空")
        # 截断超长输入，控制成本
        text = text[: settings.max_input_chars]
        data = self.llm.classify_json(self.system, text, SCHEMA_SIG)
        return _coerce(data)
