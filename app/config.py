from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: Literal["openrouter", "nvidia", "gemini"] = "nvidia"
    openrouter_api_key: SecretStr | None = None
    openrouter_main_model: str = "openrouter/free"
    openrouter_small_model: str = "openrouter/free"
    openrouter_structured_fallback_model: str = "scaledown/toolcall:free"
    nvidia_api_key: SecretStr | None = None
    nvidia_main_model: str = "thinkingmachines/inkling-2-mini"
    nvidia_small_model: str = "thinkingmachines/inkling-2-mini"
    gemini_api_key: SecretStr | None = None
    gemini_main_model: str = "gemini-3.8-flash"
    gemini_small_model: str = "gemini-3.5-flash-lite"
    groq_api_key: SecretStr | None = None
    groq_guardrail_model: str = "openai/gpt-oss-120b"

    adzuna_app_id: SecretStr | None = None
    adzuna_app_key: SecretStr | None = None
    adzuna_country: str = "in"
    himalayas_api_key: SecretStr | None = None
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    database_path: Path = Path("data/market_scout.sqlite3")
    max_query_tokens: int = Field(default=1200, ge=128, le=100_000)
    content_cache_ttl_seconds: int = Field(default=1800, ge=0, le=604_800)
    max_postings: int = Field(default=250, ge=1, le=1000)
    min_postings_for_brief: int = Field(default=20, ge=1, le=250)
    analysis_batch_size: int = Field(default=100, ge=1, le=100)
    adzuna_results_per_page: int = Field(default=50, ge=1, le=50)
    request_timeout_seconds: float = Field(default=15.0, gt=0, le=120)


    @field_validator("adzuna_country")
    @classmethod
    def normalize_country(cls, value: str) -> str:
        normalized = value.strip().lower()
        if len(normalized) != 2 or not normalized.isalpha():
            raise ValueError("ADZUNA_COUNTRY must be a two-letter country code")
        return normalized

    @property
    def selected_api_key(self) -> str | None:
        value = {
            "openrouter": self.openrouter_api_key,
            "nvidia": self.nvidia_api_key,
            "gemini": self.gemini_api_key,
        }[self.llm_provider]
        key = value.get_secret_value().strip() if value else ""
        return key or None

    @property
    def selected_main_model(self) -> str:
        return {
            "openrouter": self.openrouter_main_model,
            "nvidia": self.nvidia_main_model,
            "gemini": self.gemini_main_model,
        }[self.llm_provider]

    @property
    def selected_small_model(self) -> str:
        return {
            "openrouter": self.openrouter_small_model,
            "nvidia": self.nvidia_small_model,
            "gemini": self.gemini_small_model,
        }[self.llm_provider]

    @property
    def selected_base_url(self) -> str:
        if self.llm_provider == "openrouter":
            return "https://openrouter.ai/api/v1"
        return "https://integrate.api.nvidia.com/v1"

    @property
    def selected_groq_api_key(self) -> str | None:
        key = self.groq_api_key.get_secret_value().strip() if self.groq_api_key else ""
        return key or None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

