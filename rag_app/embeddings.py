from __future__ import annotations

from langchain_ollama import OllamaEmbeddings

from rag_app.config import settings


def get_embedding_client() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )
