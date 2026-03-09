from __future__ import annotations

from collections import defaultdict
import re

from rag_app.config import settings
from rag_app.db import PgVectorStore
from rag_app.embeddings import get_embedding_client
from rag_app.models import Citation, RetrievedChunk, RetrievalBundle


class HybridRetriever:
    def __init__(self) -> None:
        self.store = PgVectorStore()
        self.embedder = get_embedding_client()

    def retrieve(
        self,
        query: str,
        query_entities: list[str],
        query_variants: list[str] | None = None,
        expand_for_enumeration: bool = False,
    ) -> RetrievalBundle:
        variants = [query] + (query_variants or [])
        seen_queries = []
        seen_query_keys = set()
        for q in variants:
            key = q.strip().lower()
            if not key or key in seen_query_keys:
                continue
            seen_query_keys.add(key)
            seen_queries.append(q.strip())

        semantic_hits: list[RetrievedChunk] = []
        lexical_hits: list[RetrievedChunk] = []
        semantic_k = settings.top_k * 2 if expand_for_enumeration else settings.top_k
        lexical_k = settings.top_k * 4 if expand_for_enumeration else settings.top_k
        for q in seen_queries:
            query_emb = self.embedder.embed_query(q)
            semantic_hits.extend(self.store.semantic_search(query_emb, semantic_k))
            terms = _lexical_terms(q, query_entities)
            lexical_hits.extend(self.store.lexical_search(q, terms, lexical_k))

        graph_hits = self.store.graph_search(query_entities, settings.graph_k)
        result_k = max(settings.top_k, settings.graph_k) * (3 if expand_for_enumeration else 1)
        merged = _merge_hits(semantic_hits, graph_hits, lexical_hits, result_k)

        citations = [Citation(chunk_id=c.chunk_id, doc_name=c.doc_name, section=c.section) for c in merged]
        return RetrievalBundle(chunks=merged, citations=citations)


def _merge_hits(
    semantic_hits: list[RetrievedChunk],
    graph_hits: list[RetrievedChunk],
    lexical_hits: list[RetrievedChunk],
    result_k: int,
) -> list[RetrievedChunk]:
    by_chunk: dict[str, RetrievedChunk] = {}
    score_map = defaultdict(float)

    for idx, hit in enumerate(semantic_hits):
        by_chunk[hit.chunk_id] = hit
        score_map[hit.chunk_id] += hit.score + (len(semantic_hits) - idx) * 0.05

    for idx, hit in enumerate(graph_hits):
        by_chunk.setdefault(hit.chunk_id, hit)
        score_map[hit.chunk_id] += 0.25 + hit.score * 0.1 + (len(graph_hits) - idx) * 0.03

    for idx, hit in enumerate(lexical_hits):
        by_chunk.setdefault(hit.chunk_id, hit)
        score_map[hit.chunk_id] += 0.35 + hit.score * 0.35 + (len(lexical_hits) - idx) * 0.04

    ranked = sorted(by_chunk.values(), key=lambda h: score_map[h.chunk_id], reverse=True)
    return ranked[:result_k]


def build_context(chunks: list[RetrievedChunk], max_chars: int = 12000) -> str:
    lines = []
    total = 0
    for idx, chunk in enumerate(chunks, start=1):
        block = (
            f"[{idx}] chunk_id={chunk.chunk_id} doc={chunk.doc_name} section={chunk.section}\n"
            f"{chunk.text}\n"
        )
        if total + len(block) > max_chars:
            break
        lines.append(block)
        total += len(block)
    return "\n".join(lines)


def _lexical_terms(query: str, entities: list[str]) -> list[str]:
    words = re.findall(r"[a-z0-9\-]+", query.lower())
    out = []
    seen = set()
    for token in entities + words:
        t = token.strip().lower()
        if len(t) < 3:
            continue
        if t in {"the", "and", "for", "with", "that", "from", "where", "there", "every"}:
            continue
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out[:24]
