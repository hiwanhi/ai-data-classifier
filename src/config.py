"""Central configuration: every parameter is read from environment variables
with safe defaults.

Deploying only requires editing .env, never the code -- a baseline requirement
for production-grade automation.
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
    # ---- OpenAI access ----
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str | None = os.getenv("OPENAI_BASE_URL") or None
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")

    # ---- Classification config (categories are customizable per business) ----
    categories: list[str] = field(default_factory=_default_categories)

    # ---- Batching ----
    batch_size: int = int(os.getenv("BATCH_SIZE", "20"))

    # ---- Cost / safety gates ----
    token_budget: int = int(os.getenv("TOKEN_BUDGET", "200000"))
    max_input_chars: int = int(os.getenv("MAX_INPUT_CHARS", "4000"))  # truncate per message to cap cost

    # ---- Storage ----
    db_path: str = os.getenv("DB_PATH", "storage/classified.db")
    cache_path: str = os.getenv("CACHE_PATH", "storage/llm_cache.json")

    def validate(self) -> None:
        if not self.openai_api_key:
            raise RuntimeError(
                "Missing OPENAI_API_KEY. Copy .env.example to .env and add your key."
            )


settings = Settings()
