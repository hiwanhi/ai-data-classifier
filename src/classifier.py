"""Classification logic: build the prompt, call the LLM, validate and coerce output.

Emits a fixed schema for easy storage and downstream consumption:
    category         -- must be one of the configured categories (out-of-range -> Other)
    priority         -- low / medium / high / urgent
    sentiment        -- positive / neutral / negative
    needs_human      -- whether human intervention is required (bool)
    summary          -- one-sentence summary
    suggested_action -- suggested next step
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


# Schema signature is part of the cache key: if the categories change, the cache
# is invalidated automatically so we never read stale results.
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
    """Coerce model output into valid values; out-of-range values fall back to
    safe defaults so stored data stays clean."""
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
            raise ValueError("Input text is empty")
        # Truncate over-long input to control cost
        text = text[: settings.max_input_chars]
        data = self.llm.classify_json(self.system, text, SCHEMA_SIG)
        return _coerce(data)
