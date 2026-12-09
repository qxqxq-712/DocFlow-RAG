"""Configuration for LightRAG-Enterprise secondary development extension."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EnterpriseConfig:
    host: str = field(default_factory=lambda: os.getenv("LIGHTRAG_ENT_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("LIGHTRAG_ENT_PORT", "8010")))
    working_dir: str = field(
        default_factory=lambda: os.getenv(
            "LIGHTRAG_WORKING_DIR",
            str(Path(__file__).resolve().parent.parent / "enterprise_workspace"),
        )
    )
    llm_api_key: str = field(
        default_factory=lambda: os.getenv("LLM_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    )
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "deepseek-chat"))

    # Connects directly to our Project 3 (FastEmbed-Serving) ONNX gateway by default
    fastembed_url: str = field(
        default_factory=lambda: os.getenv("FASTEMBED_SERVING_URL", "http://127.0.0.1:8081")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    )
    embedding_dim: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "512")))

    # Semantic Cache settings
    cache_ttl_seconds: int = field(default_factory=lambda: int(os.getenv("CACHE_TTL_SECONDS", "3600")))
    cache_similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("CACHE_SIM_THRESHOLD", "0.94"))
    )


def get_config() -> EnterpriseConfig:
    return EnterpriseConfig()
