from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_app.config import settings
from rag_app.db import PgVectorStore
from rag_app.graph_agent import RAGAgentGraph
from rag_app.ingest import ingest_directory


app = FastAPI(title="Legal Hybrid RAG API", version="0.1.0")

store = PgVectorStore()
store.init_schema()

agent: RAGAgentGraph | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=3, description="User question")


class AskResponse(BaseModel):
    answer: str
    scope: str = "narrow"
    scope_reason: str = ""
    entities: list[str]
    entity_confidence: float = 0.0
    rewritten_queries: list[str] = []
    subqueries: list[dict[str, str]] = []
    sub_summaries: list[dict[str, str]] = []
    retrieval_stats: dict[str, Any] = {}
    citations: list[dict[str, str]]
    retrieved_chunks: list[dict[str, Any]] = []
    used_chunks: list[dict[str, Any]] = []


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/stats")
def stats() -> dict[str, int]:
    return store.stats()


@app.post("/ingest")
def ingest() -> dict[str, int]:
    result = ingest_directory(settings.data_raw_dir)
    return result


@app.get("/toc")
def toc() -> dict[str, Any]:
    return store.build_toc()


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    global agent

    if not settings.openai_api_key:
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY is missing")

    if agent is None:
        agent = RAGAgentGraph()

    result = agent.invoke(payload.question)
    return AskResponse(**result)
