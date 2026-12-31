"""Settings, read from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    docs_dir: Path = ROOT / "data" / "docs"
    index_dir: Path = ROOT / "data" / "index"
    models_dir: Path = ROOT / "models"
    results_dir: Path = ROOT / "evals" / "results"

    # Empty: use the index file. Set: use PostgreSQL with pgvector.
    database_url: SecretStr = SecretStr("")

    # Retrieval
    candidates: int = 30  # results taken from each search method
    rrf_k: int = 60
    rerank_depth: int = 20  # merged results the reranker reads
    top_k: int = 5  # sections given to the language model
    # Refuse without calling the language model when both signals are below these.
    # Chosen on the development set.
    min_rerank_score: float = -8.0
    min_similarity: float = 0.58

    # Any API that follows the OpenAI chat completions format
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""
    llm_timeout_seconds: float = 30.0
    # Reasoning models spend part of this before they write, so do not set it too low
    llm_max_tokens: int = 1500

    # Public demo limits
    rate_limit_per_minute: int = 10
    llm_daily_limit: int = 200
    # Turn on only behind a proxy that sets X-Forwarded-For, such as Render
    trust_proxy: bool = False

    # Lets remote MCP clients use /mcp with this token. Empty turns /mcp off.
    mcp_token: SecretStr = SecretStr("")
    # The invented orders go back to their first state after this long
    demo_reset_seconds: float = 3600

    onnx_threads: int = 1

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key.get_secret_value() and self.llm_model)


@lru_cache
def get_settings() -> Settings:
    return Settings()
