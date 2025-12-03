"""Configuration management for the Multilingual RAG system."""

import os
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Groq API Configuration
    groq_api_key: str = Field(default="", env="GROQ_API_KEY")

    # Model Configuration
    embedding_model: str = Field(
        default="paraphrase-multilingual-MiniLM-L12-v2",
        env="EMBEDDING_MODEL"
    )
    llm_model: str = Field(
        default="openai/gpt-oss-120b",
        env="LLM_MODEL"
    )

    # Database Configuration
    database_url: str = Field(
        default="sqlite:///./data/rag.db",
        env="DATABASE_URL"
    )

    # RAG Configuration
    default_top_k: int = Field(default=5, env="DEFAULT_TOP_K")
    chunk_size: int = Field(default=512, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=50, env="CHUNK_OVERLAP")

    # Cache Configuration
    cache_ttl: int = Field(default=3600, env="CACHE_TTL")
    max_cache_size: int = Field(default=1000, env="MAX_CACHE_SIZE")

    # API Configuration
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    debug: bool = Field(default=True, env="DEBUG")

    # Paths
    base_dir: Path = Path(__file__).parent.parent
    data_dir: Path = base_dir / "data"
    raw_data_dir: Path = data_dir / "raw"
    index_dir_name: str = Field(default="index", env="INDEX_DIR")

    @property
    def index_dir(self) -> Path:
        """Get the index directory path."""
        return self.data_dir / self.index_dir_name

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Ensure directories exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)  # Uses property


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the global settings instance."""
    return settings
