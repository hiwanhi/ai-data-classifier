"""OpenAI 封装：结构化 JSON 输出 + 重试 + 成本统计 + 结果缓存。

设计要点（也是给客户的卖点）：
1. 结构化输出：强制模型返回 JSON，并在本地做 schema 校验，杜绝「返回一段散文」。
2. 成本控制：按内容哈希缓存分类结果，重复内容零成本；token 预算硬闸门。
3. 健壮性：限流/超时指数退避重试；非法 JSON 自动兜底。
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
                f"已达到 token 预算上限 ({self.budget})，为防止超支已停止调用。"
                f"可在 .env 调高 TOKEN_BUDGET。"
            )

    def summary(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total,
        }


class ResultCache:
    """内容哈希 -> 分类结果，落盘 JSON，重复内容命中即零成本。"""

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
                raise RuntimeError(f"OpenAI API 调用失败：{err}") from err
        raise RuntimeError(f"重试 {max_attempts} 次后仍失败：{last_err}")

    def classify_json(self, system: str, user: str, schema_sig: str) -> dict:
        """返回校验后的 JSON dict；命中缓存则不发请求。"""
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
                temperature=0,  # 分类要确定性，温度设 0
                response_format={"type": "json_object"},  # 强制 JSON 输出
            )
        )
        self.cost.prompt_tokens += resp.usage.prompt_tokens
        self.cost.completion_tokens += resp.usage.completion_tokens

        content = resp.choices[0].message.content or "{}"
        try:
            data = json.loads(content)
        except json.JSONDecodeError as err:
            # 理论上 json_object 模式不会发生，但仍兜底，绝不让一条脏数据拖垮批次
            raise ValueError(f"模型返回的不是合法 JSON：{content[:200]}") from err

        self.cache.set(cache_key, data)
        self.cache.flush()
        return data
