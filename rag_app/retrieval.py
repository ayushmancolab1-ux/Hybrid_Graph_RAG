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
        entity_confidence: float = 0.0,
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

        if expand_for_enumeration and _is_community_service_query(query):
            # Force phrase-centric recall for count questions about community service.
            targeted_terms = [
                "community service",
                "bns",
                "bharatiya nyaya sanhita",
                "offence",
                "punishment",
                "section",
            ]
            lexical_hits.extend(
                self.store.lexical_search(
                    "community service punishment offence section bns",
                    targeted_terms,
                    settings.top_k * 8,
                )
            )

        graph_hits = self.store.graph_search(query_entities, settings.graph_k)
        result_k = max(settings.top_k, settings.graph_k) * (3 if expand_for_enumeration else 1)
        merged = _merge_hits(
            semantic_hits,
            graph_hits,
            lexical_hits,
            result_k,
            entity_confidence=entity_confidence,
        )
        diagnostics = _collect_diagnostics(semantic_hits, graph_hits, lexical_hits)
        stats = _collect_retrieval_stats(semantic_hits, graph_hits, lexical_hits, merged)

        citations = [Citation(chunk_id=c.chunk_id, doc_name=c.doc_name, section=c.section) for c in merged]
        return RetrievalBundle(
            chunks=merged,
            citations=citations,
            retrieval_diagnostics=diagnostics,
            retrieval_stats=stats,
        )


def _merge_hits(
    semantic_hits: list[RetrievedChunk],
    graph_hits: list[RetrievedChunk],
    lexical_hits: list[RetrievedChunk],
    result_k: int,
    entity_confidence: float,
) -> list[RetrievedChunk]:
    by_chunk: dict[str, RetrievedChunk] = {}
    score_map = defaultdict(float)
    semantic_ids = {h.chunk_id for h in semantic_hits}
    lexical_ids = {h.chunk_id for h in lexical_hits}

    for idx, hit in enumerate(semantic_hits):
        by_chunk[hit.chunk_id] = hit
        score_map[hit.chunk_id] += hit.score + (len(semantic_hits) - idx) * 0.05

    for idx, hit in enumerate(graph_hits):
        by_chunk.setdefault(hit.chunk_id, hit)
        overlap_bonus = 1.0 if (hit.chunk_id in semantic_ids or hit.chunk_id in lexical_ids) else 0.0
        confidence_bonus = 0.4 if entity_confidence >= 0.65 else 0.0
        graph_weight = 0.06 + overlap_bonus * 0.12 + confidence_bonus
        graph_bias = 0.18 + overlap_bonus * 0.1 + confidence_bonus * 0.5
        score_map[hit.chunk_id] += graph_bias + hit.score * graph_weight + (len(graph_hits) - idx) * 0.03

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


def _is_community_service_query(query: str) -> bool:
    q = query.lower()
    return "community service" in q and ("bns" in q or "bharatiya nyaya sanhita" in q)


def _collect_diagnostics(
    semantic_hits: list[RetrievedChunk],
    graph_hits: list[RetrievedChunk],
    lexical_hits: list[RetrievedChunk],
) -> dict[str, dict[str, float | list[str]]]:
    by_chunk: dict[str, dict[str, float | list[str]]] = {}

    def _touch(chunk_id: str) -> dict[str, float | list[str]]:
        entry = by_chunk.setdefault(
            chunk_id,
            {
                "sources": [],
                "semantic_score": 0.0,
                "graph_score": 0.0,
                "lexical_score": 0.0,
            },
        )
        return entry

    for hit in semantic_hits:
        entry = _touch(hit.chunk_id)
        sources = entry["sources"]
        if isinstance(sources, list) and "semantic" not in sources:
            sources.append("semantic")
        entry["semantic_score"] = max(float(entry["semantic_score"]), float(hit.score))

    for hit in graph_hits:
        entry = _touch(hit.chunk_id)
        sources = entry["sources"]
        if isinstance(sources, list) and "graph" not in sources:
            sources.append("graph")
        entry["graph_score"] = max(float(entry["graph_score"]), float(hit.score))

    for hit in lexical_hits:
        entry = _touch(hit.chunk_id)
        sources = entry["sources"]
        if isinstance(sources, list) and "lexical" not in sources:
            sources.append("lexical")
        entry["lexical_score"] = max(float(entry["lexical_score"]), float(hit.score))

    return by_chunk


def _collect_retrieval_stats(
    semantic_hits: list[RetrievedChunk],
    graph_hits: list[RetrievedChunk],
    lexical_hits: list[RetrievedChunk],
    merged_hits: list[RetrievedChunk],
) -> dict[str, int]:
    semantic_ids = {h.chunk_id for h in semantic_hits}
    graph_ids = {h.chunk_id for h in graph_hits}
    lexical_ids = {h.chunk_id for h in lexical_hits}

    return {
        "semantic_hit_count": len(semantic_hits),
        "graph_hit_count": len(graph_hits),
        "lexical_hit_count": len(lexical_hits),
        "semantic_unique_chunks": len(semantic_ids),
        "graph_unique_chunks": len(graph_ids),
        "lexical_unique_chunks": len(lexical_ids),
        "graph_semantic_overlap": len(graph_ids & semantic_ids),
        "graph_lexical_overlap": len(graph_ids & lexical_ids),
        "final_chunk_count": len(merged_hits),
    }
