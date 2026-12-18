"""Application configuration loaded from environment variables and optional .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def _split_csv(val: str) -> list[str]:
    return [item.strip() for item in val.split(",") if item.strip()]


@dataclass
class Settings:
    app_host: str = field(default_factory=lambda: os.environ.get("APP_HOST", "127.0.0.1"))
    app_port: int = field(default_factory=lambda: int(os.environ.get("APP_PORT", "8000")))
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("DATA_DIR", "./data")).resolve())

    default_repo_url: str = field(
        default_factory=lambda: os.environ.get("DEFAULT_REPO_URL", "https://github.com/langchain-ai/langgraph")
    )
    default_repo_name: str = field(default_factory=lambda: os.environ.get("DEFAULT_REPO_NAME", "langgraph"))
    default_priority_paths: list[str] = field(
        default_factory=lambda: _split_csv(
            os.environ.get(
                "DEFAULT_PRIORITY_PATHS",
                "libs/langgraph/langgraph,libs/checkpoint/langgraph,libs/prebuilt/langgraph",
            )
        )
    )
    default_exclude_dirs: list[str] = field(
        default_factory=lambda: _split_csv(os.environ.get("DEFAULT_EXCLUDE_DIRS", "docs,examples,bench"))
    )

    # Vector Database (Qdrant)
    qdrant_url: str = field(default_factory=lambda: os.environ.get("QDRANT_URL", "").strip())
    qdrant_api_key: str = field(default_factory=lambda: os.environ.get("QDRANT_API_KEY", "").strip())

    # Embeddings
    embedding_provider: str = field(default_factory=lambda: os.environ.get("EMBEDDING_PROVIDER", "tfidf").strip())
    embedding_dim: int = field(default_factory=lambda: int(os.environ.get("EMBEDDING_DIM", "256")))
    embedding_model: str = field(default_factory=lambda: os.environ.get("EMBEDDING_MODEL", "").strip())

    # LLM Chat Provider
    llm_provider: str = field(default_factory=lambda: os.environ.get("LLM_PROVIDER", "auto").strip().lower())
    llm_model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "").strip())
    openai_api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", "").strip())
    openai_base_url: str = field(
        default_factory=lambda: os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    )
    gemini_api_key: str = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY", "").strip())
    anthropic_api_key: str = field(default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY", "").strip())
    ollama_host: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip().rstrip("/")
    )

    @property
    def qdrant_local_path(self) -> Path:
        return self.data_dir / "qdrant_db"

    @property
    def indexes_dir(self) -> Path:
        return self.data_dir / "indexes"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.indexes_dir.mkdir(parents=True, exist_ok=True)
        if not self.qdrant_url:
            self.qdrant_local_path.mkdir(parents=True, exist_ok=True)

    def resolved_llm_provider(self) -> str:
        if self.llm_provider != "auto":
            return self.llm_provider
        if self.openai_api_key:
            return "openai"
        if self.gemini_api_key:
            return "gemini"
        if self.anthropic_api_key:
            return "anthropic"
        return "grounded"

    def default_model_for(self, provider: str) -> str:
        if self.llm_model:
            return self.llm_model
        return {
            "openai": "gpt-4o-mini",
            "gemini": "gemini-2.5-flash",
            "anthropic": "claude-sonnet-4-20250514",
            "ollama": "qwen2.5-coder:7b",
            "grounded": "ast-hybrid-synthesizer-v1",
        }.get(provider, "ast-hybrid-synthesizer-v1")


def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
