from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_name: str
    section: str
    parent_section: str | None
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EntityRelation:
    subject: str
    relation: str
    object: str
    chunk_id: str


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_name: str
    section: str
    text: str
    score: float


@dataclass
class Citation:
    chunk_id: str
    doc_name: str
    section: str


@dataclass
class RetrievalBundle:
    chunks: list[RetrievedChunk]
    citations: list[Citation]
    retrieval_diagnostics: dict[str, Any]
    retrieval_stats: dict[str, Any]
