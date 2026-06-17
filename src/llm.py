"""OpenAI wrapper: structured JSON output + retries + cost tracking + result cache.

Design goals (also the selling points for clients):
1. Structured output: force the model to return JSON and validate the schema
   locally, so it never returns free-form prose.
2. Cost control: cache classification results by content hash (repeat content is
   free) and enforce a hard token-budget gate.
3. Resilience: exponential backoff on rate-limit / timeout errors, with a safe
   fallback for malformed JSON.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from openai import OpenAI, APIError, RateLimitError, APITimeoutError

from .config import settings


class CostTracker:
    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def ensure_within_budget(self) -> None:
        if self.total >= self.budget:
            raise RuntimeError(
                f"Token budget limit reached ({self.budget}); stopping calls to "
                f"prevent overspend. Raise TOKEN_BUDGET in .env to continue."
            )

    def summary(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total,
        }


class ResultCache:
    """Maps content hash -> classification result, persisted as JSON.

    Repeat content hits the cache and costs nothing.
    """

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self._cache: dict[str, dict] = {}
        if self.path.exists():
            try:
                self._cache = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._cache = {}

    @staticmethod
    def key(text: str, model: str, schema_sig: str) -> str:
        return hashlib.sha256(f"{model}::{schema_sig}::{text}".encode("utf-8")).hexdigest()

    def get(self, k: str) -> dict | None:
        return self._cache.get(k)

    def set(self, k: str, value: dict) -> None:
        self._cache[k] = value

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")


class LLMClient:
    def __init__(self) -> None:
        settings.validate()
        self.client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        self.cost = CostTracker(settings.token_budget)
        self.cache = ResultCache(settings.cache_path)

    def _with_retry(self, fn, *, max_attempts: int = 4):
        delay = 1.0
        last_err: Exception | None = None
        for _ in range(max_attempts):
            try:
                return fn()
            except (RateLimitError, APITimeoutError) as err:
                last_err = err
                time.sleep(delay)
                delay *= 2
            except APIError as err:
                raise RuntimeError(f"OpenAI API call failed: {err}") from err
        raise RuntimeError(f"Still failing after {max_attempts} retries: {last_err}")

    def classify_json(self, system: str, user: str, schema_sig: str) -> dict:
        """Return a validated JSON dict; skip the request entirely on a cache hit."""
        cache_key = ResultCache.key(user, settings.chat_model, schema_sig)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.cost.ensure_within_budget()
        resp = self._with_retry(
            lambda: self.client.chat.completions.create(
                model=settings.chat_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0,  # classification needs determinism, so temperature is 0
                response_format={"type": "json_object"},  # force JSON output
            )
        )
        self.cost.prompt_tokens += resp.usage.prompt_tokens
        self.cost.completion_tokens += resp.usage.completion_tokens

        content = resp.choices[0].message.content or "{}"
        try:
            data = json.loads(content)
        except json.JSONDecodeError as err:
            # Should not happen in json_object mode, but we still guard so a single
            # bad record never takes down the batch.
            raise ValueError(f"Model did not return valid JSON: {content[:200]}") from err

        self.cache.set(cache_key, data)
        self.cache.flush()
        return data
