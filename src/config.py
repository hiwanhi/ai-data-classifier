"""集中配置：所有参数从环境变量读取，带安全默认值。

客户部署时只改 .env，不动代码——生产级自动化工具的基本要求。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _default_categories() -> list[str]:
    raw = os.getenv("CATEGORIES", "Sales,Support,Billing,Spam,Other")
    return [c.strip() for c in raw.split(",") if c.strip()]


@dataclass(frozen=True)
class Settings:
    # ---- OpenAI 接入 ----
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str | None = os.getenv("OPENAI_BASE_URL") or None
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")

    # ---- 分类配置（可按客户业务自定义类目）----
    categories: list[str] = field(default_factory=_default_categories)

    # ---- 批处理 ----
    batch_size: int = int(os.getenv("BATCH_SIZE", "20"))

    # ---- 成本 / 安全闸门 ----
    token_budget: int = int(os.getenv("TOKEN_BUDGET", "200000"))
    max_input_chars: int = int(os.getenv("MAX_INPUT_CHARS", "4000"))  # 单条文本截断，防超长

    # ---- 存储 ----
    db_path: str = os.getenv("DB_PATH", "storage/classified.db")
    cache_path: str = os.getenv("CACHE_PATH", "storage/llm_cache.json")

    def validate(self) -> None:
        if not self.openai_api_key:
            raise RuntimeError(
                "缺少 OPENAI_API_KEY，请复制 .env.example 为 .env 并填入你的 key。"
            )


settings = Settings()
