from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "768"))

    postgres_dsn: str = os.getenv(
        "POSTGRES_DSN",
        "",
    )

    data_raw_dir: Path = Path(os.getenv("DATA_RAW_DIR", "./data/raw"))
    toc_path: Path = Path(os.getenv("TOC_PATH", "./data/index/entity_relation_toc.json"))

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1400"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "180"))
    top_k: int = int(os.getenv("TOP_K", "8"))
    graph_k: int = int(os.getenv("GRAPH_K", "6"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()
