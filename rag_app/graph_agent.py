from __future__ import annotations

import json
import re
from collections.abc import Generator
from typing import Any, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from rag_app.config import settings
from rag_app.nlp import (
    classify_query_scope,
    compute_entity_confidence,
    extract_query_entities,
    rewrite_query_variants,
    plan_broad_subqueries,
)
from rag_app.retrieval import HybridRetriever, build_context


SUBSUMMARY_PROMPT = """
You are summarizing one subset of legal retrieval results.
Return a concise, factual summary grounded only in provided context.
Include only supported points and cite chunk ids inline like [chk_xxx].
If context is insufficient, say exactly what is missing.
""".strip()


FINAL_SYNTHESIS_PROMPT = """
You are producing a broad legal overview from multiple sub-summaries.
Requirements:
- Be explicit that this is an overview, not exhaustive section-by-section definition.
- Structure with headings: Scope, Chapter-wise/Topic-wise Overview, Key Provisions, Limits.
- Preserve and include citation chunk ids [chk_xxx] from source summaries.
- If evidence is partial, state what is not covered.
- Do not invent provisions.
""".strip()


class AgentState(TypedDict, total=False):
    question: str
    scope: str
    scope_reason: str
    rewritten_queries: list[str]
    entities: list[str]
    entity_confidence: float
    is_enumeration: bool

    context: str
    citations: list[dict[str, str]]
    retrieved_chunks: list[dict[str, Any]]
    retrieval_stats: dict[str, Any]

    subqueries: list[dict[str, str]]
    subquery_results: list[dict[str, Any]]
    sub_summaries: list[dict[str, str]]

    answer: str


class RAGAgentGraph:
    def __init__(self) -> None:
        self.retriever = HybridRetriever()
        self.llm = ChatOpenAI(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            temperature=0,
        )
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("rewrite_query", self.rewrite_query)
        graph.add_node("classify_scope", self.classify_scope)
        graph.add_node("extract_entities", self.extract_entities)

        graph.add_node("retrieve_context", self.retrieve_context)
        graph.add_node("answer", self.answer)

        graph.add_node("plan_subqueries", self.plan_subqueries)
        graph.add_node("retrieve_per_subquery", self.retrieve_per_subquery)
        graph.add_node("summarize_subresults", self.summarize_subresults)
        graph.add_node("synthesize_final_answer", self.synthesize_final_answer)

        graph.add_edge(START, "rewrite_query")
        graph.add_edge("rewrite_query", "classify_scope")
        graph.add_edge("classify_scope", "extract_entities")
        graph.add_conditional_edges(
            "extract_entities",
            self.route_scope,
            {
                "narrow": "retrieve_context",
                "broad": "plan_subqueries",
            },
        )

        graph.add_edge("retrieve_context", "answer")
        graph.add_edge("answer", END)

        graph.add_edge("plan_subqueries", "retrieve_per_subquery")
        graph.add_edge("retrieve_per_subquery", "summarize_subresults")
        graph.add_edge("summarize_subresults", "synthesize_final_answer")
        graph.add_edge("synthesize_final_answer", END)

        return graph.compile()

    def route_scope(self, state: AgentState) -> str:
        scope = state.get("scope", "narrow")
        return "broad" if scope == "broad" else "narrow"

    def rewrite_query(self, state: AgentState) -> AgentState:
        question = state["question"]
        rewritten = rewrite_query_variants(question)
        is_enumeration = _is_enumeration_query(question)
        return {**state, "rewritten_queries": rewritten, "is_enumeration": is_enumeration}

    def classify_scope(self, state: AgentState) -> AgentState:
        scope, reason = classify_query_scope(state["question"])
        return {**state, "scope": scope, "scope_reason": reason}

    def extract_entities(self, state: AgentState) -> AgentState:
        question = state["question"]
        rewritten = state.get("rewritten_queries", [])
        entity_source = " ".join([question] + rewritten[:1]).strip()
        entities = extract_query_entities(entity_source)
        confidence = compute_entity_confidence(entities)
        return {**state, "entities": entities, "entity_confidence": confidence}

    def retrieve_context(self, state: AgentState) -> AgentState:
        question = state["question"]
        rewritten = state.get("rewritten_queries", [])
        entities = state.get("entities", [])
        is_enumeration = state.get("is_enumeration", False)
        confidence = state.get("entity_confidence", 0.0)
        bundle = self.retriever.retrieve(
            question,
            entities,
            rewritten,
            expand_for_enumeration=is_enumeration,
            entity_confidence=confidence,
        )

        max_chars = 24000 if is_enumeration else 12000
        context = build_context(bundle.chunks, max_chars=max_chars)
        citations = [
            {
                "chunk_id": c.chunk_id,
                "doc_name": c.doc_name,
                "section": c.section,
            }
            for c in bundle.citations
        ]
        retrieved_chunks = _pack_chunks(bundle.chunks, bundle.retrieval_diagnostics)

        return {
            **state,
            "context": context,
            "citations": citations,
            "retrieved_chunks": retrieved_chunks,
            "retrieval_stats": bundle.retrieval_stats,
        }

    def answer(self, state: AgentState) -> AgentState:
        question = state["question"]
        context = state.get("context", "")
        is_enumeration = state.get("is_enumeration", False)

        if not context:
            return {
                **state,
                "answer": "I could not find relevant context in the indexed documents.",
            }

        messages = _build_narrow_messages(question, context, is_enumeration)
        response = self.llm.invoke(messages)
        answer_text = response.content if isinstance(response.content, str) else str(response.content)
        answer_text = _sanitize_citations(answer_text, state.get("citations", []))

        return {**state, "answer": answer_text}

    def plan_subqueries(self, state: AgentState) -> AgentState:
        question = state["question"]
        subqueries = plan_broad_subqueries(question)
        return {**state, "subqueries": subqueries}

    def retrieve_per_subquery(self, state: AgentState) -> AgentState:
        entities = state.get("entities", [])
        confidence = state.get("entity_confidence", 0.0)
        subqueries = state.get("subqueries", [])

        all_results: list[dict[str, Any]] = []
        combined_stats = {
            "semantic_hit_count": 0,
            "graph_hit_count": 0,
            "lexical_hit_count": 0,
            "semantic_unique_chunks": 0,
            "graph_unique_chunks": 0,
            "lexical_unique_chunks": 0,
            "graph_semantic_overlap": 0,
            "graph_lexical_overlap": 0,
            "final_chunk_count": 0,
        }

        seen_final_chunks = set()
        for sq in subqueries[:8]:
            sq_query = sq.get("query", "").strip()
            if not sq_query:
                continue

            bundle = self.retriever.retrieve(
                sq_query,
                entities,
                [sq_query],
                expand_for_enumeration=True,
                entity_confidence=confidence,
            )
            top_chunks = _prefer_hierarchy_chunks(bundle.chunks, keep=5)
            packed = _pack_chunks(top_chunks, bundle.retrieval_diagnostics)
            context = build_context(top_chunks, max_chars=7000)

            all_results.append(
                {
                    "topic": sq.get("topic", "General"),
                    "query": sq_query,
                    "context": context,
                    "chunks": packed,
                    "stats": bundle.retrieval_stats,
                }
            )

            for k, v in bundle.retrieval_stats.items():
                if isinstance(v, int):
                    combined_stats[k] = int(combined_stats.get(k, 0)) + v
            for ch in top_chunks:
                seen_final_chunks.add(ch.chunk_id)

        combined_stats["final_chunk_count"] = len(seen_final_chunks)

        citations = _unique_citations_from_subresults(all_results)
        retrieved_chunks = _unique_chunks_from_subresults(all_results)

        return {
            **state,
            "subquery_results": all_results,
            "citations": citations,
            "retrieved_chunks": retrieved_chunks,
            "retrieval_stats": combined_stats,
        }

    def summarize_subresults(self, state: AgentState) -> AgentState:
        subresults = state.get("subquery_results", [])
        summaries: list[dict[str, str]] = []
        for item in subresults:
            topic = item.get("topic", "General")
            query = item.get("query", "")
            context = item.get("context", "")
            if not context.strip():
                summaries.append(
                    {
                        "topic": topic,
                        "summary": f"No sufficient context retrieved for topic: {topic}.",
                    }
                )
                continue

            user = (
                f"Topic: {topic}\n"
                f"Sub-query: {query}\n\n"
                f"Context:\n{context}\n\n"
                "Summarize only supported legal points with citations."
            )
            response = self.llm.invoke([("system", SUBSUMMARY_PROMPT), ("human", user)])
            summary_text = response.content if isinstance(response.content, str) else str(response.content)
            summaries.append({"topic": topic, "summary": summary_text})

        return {**state, "sub_summaries": summaries}

    def synthesize_final_answer(self, state: AgentState) -> AgentState:
        question = state["question"]
        summaries = state.get("sub_summaries", [])
        if not summaries:
            return {
                **state,
                "answer": (
                    "The question is broad and requires chapter-wise coverage, but there was insufficient "
                    "retrieved context to produce a grounded overview."
                ),
            }

        summary_blob = "\n\n".join(
            [f"## {s.get('topic','General')}\n{s.get('summary','')}" for s in summaries]
        )
        user = (
            f"Question: {question}\n\n"
            "Sub-summaries:\n"
            f"{summary_blob}\n\n"
            "Create a structured broad overview grounded in these sub-summaries."
        )

        response = self.llm.invoke([("system", FINAL_SYNTHESIS_PROMPT), ("human", user)])
        answer_text = response.content if isinstance(response.content, str) else str(response.content)
        answer_text = _sanitize_citations(answer_text, state.get("citations", []))
        return {**state, "answer": answer_text}

    def invoke(self, question: str) -> dict[str, Any]:
        result = self.graph.invoke({"question": question})
        return self._format_result(result)

    def prepare(self, question: str) -> AgentState:
        state: AgentState = {"question": question}
        state = self.rewrite_query(state)
        state = self.classify_scope(state)
        state = self.extract_entities(state)
        if state.get("scope") == "broad":
            state = self.plan_subqueries(state)
            state = self.retrieve_per_subquery(state)
            state = self.summarize_subresults(state)
        else:
            state = self.retrieve_context(state)
        return state

    def stream_answer(self, prepared_state: AgentState) -> Generator[str, None, None]:
        scope = prepared_state.get("scope", "narrow")
        if scope == "broad":
            summaries = prepared_state.get("sub_summaries", [])
            summary_blob = "\n\n".join(
                [f"## {s.get('topic','General')}\n{s.get('summary','')}" for s in summaries]
            )
            user = (
                f"Question: {prepared_state.get('question','')}\n\n"
                f"Sub-summaries:\n{summary_blob}\n\n"
                "Create a structured broad overview grounded in these sub-summaries."
            )
            messages = [("system", FINAL_SYNTHESIS_PROMPT), ("human", user)]
        else:
            question = prepared_state["question"]
            context = prepared_state.get("context", "")
            is_enumeration = prepared_state.get("is_enumeration", False)
            messages = _build_narrow_messages(question, context, is_enumeration)

        for chunk in self.llm.stream(messages):
            content = chunk.content if isinstance(chunk.content, str) else str(chunk.content)
            if content:
                yield content

    def finalize_streamed_answer(self, raw_answer: str, prepared_state: AgentState) -> dict[str, Any]:
        sanitized = _sanitize_citations(raw_answer, prepared_state.get("citations", []))
        return self._format_result({**prepared_state, "answer": sanitized})

    def _format_result(self, state: AgentState) -> dict[str, Any]:
        answer_text = state.get("answer", "")
        citations = state.get("citations", [])
        retrieved_chunks = state.get("retrieved_chunks", [])
        used_chunks = _extract_used_chunks(answer_text, retrieved_chunks)
        return {
            "answer": answer_text,
            "scope": state.get("scope", "narrow"),
            "scope_reason": state.get("scope_reason", ""),
            "rewritten_queries": state.get("rewritten_queries", []),
            "entities": state.get("entities", []),
            "entity_confidence": state.get("entity_confidence", 0.0),
            "subqueries": state.get("subqueries", []),
            "sub_summaries": state.get("sub_summaries", []),
            "retrieval_stats": state.get("retrieval_stats", {}),
            "citations": citations,
            "retrieved_chunks": retrieved_chunks,
            "used_chunks": used_chunks,
        }


def _build_narrow_messages(question: str, context: str, is_enumeration: bool) -> list[tuple[str, str]]:
    system = (
        "You are a legal RAG assistant. Answer only from provided context and never use outside facts. "
        "If unsure or incomplete, explicitly say what is missing. "
        "Cite chunk ids inline like [chk_xxx] after each factual statement. "
        "Provide a detailed, structured answer with headings: 'Short Answer', 'Details', "
        "'Conditions/Exceptions', and 'Practical Interpretation'."
    )
    if is_enumeration:
        system += (
            " For count/list questions, enumerate all unique offences/provisions visible in context "
            "and then provide the final verified count."
        )
    user = f"Question: {question}\n\nContext:\n{context}"
    return [("system", system), ("human", user)]


def _is_enumeration_query(question: str) -> bool:
    q = question.lower()
    patterns = [
        r"\bhow many\b",
        r"\bnumber of\b",
        r"\bcount\b",
        r"\blist (all|the)\b",
        r"\bwhich (cases|offences|offenses|provisions)\b",
    ]
    return any(re.search(p, q) for p in patterns)


def _sanitize_citations(answer_text: str, citations: list[dict[str, str]]) -> str:
    allowed = {c.get("chunk_id", "") for c in citations}

    def _replace(match: re.Match[str]) -> str:
        chunk_id = match.group(1)
        return f"[{chunk_id}]" if chunk_id in allowed else ""

    cleaned = re.sub(r"\[(chk_[A-Za-z0-9]+)\]", _replace, answer_text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def _extract_used_chunks(answer_text: str, retrieved_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cited_ids = set(re.findall(r"\[(chk_[A-Za-z0-9]+)\]", answer_text))
    return [chunk for chunk in retrieved_chunks if chunk.get("chunk_id") in cited_ids]


def _pack_chunks(chunks: list[Any], diagnostics: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    packed = []
    for c in chunks:
        diag = diagnostics.get(c.chunk_id, {})
        packed.append(
            {
                "chunk_id": c.chunk_id,
                "doc_name": c.doc_name,
                "section": c.section,
                "text": c.text,
                "score": c.score,
                "retrieval_sources": diag.get("sources", []),
                "source_scores": {
                    "semantic": diag.get("semantic_score", 0.0),
                    "graph": diag.get("graph_score", 0.0),
                    "lexical": diag.get("lexical_score", 0.0),
                },
            }
        )
    return packed


def _prefer_hierarchy_chunks(chunks: list[Any], keep: int) -> list[Any]:
    def boost(section: str) -> int:
        s = section.lower()
        score = 0
        for k in ("chapter", "part", "summary", "overview", "introduction", "section", "definitions"):
            if k in s:
                score += 1
        return score

    ranked = sorted(chunks, key=lambda c: (boost(c.section), c.score), reverse=True)
    out = []
    seen = set()
    for c in ranked:
        if c.chunk_id in seen:
            continue
        seen.add(c.chunk_id)
        out.append(c)
        if len(out) >= keep:
            break
    return out


def _unique_citations_from_subresults(subresults: list[dict[str, Any]]) -> list[dict[str, str]]:
    seen = set()
    out = []
    for item in subresults:
        for chunk in item.get("chunks", []):
            cid = chunk.get("chunk_id", "")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            out.append(
                {
                    "chunk_id": cid,
                    "doc_name": chunk.get("doc_name", ""),
                    "section": chunk.get("section", ""),
                }
            )
    return out


def _unique_chunks_from_subresults(subresults: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for item in subresults:
        for chunk in item.get("chunks", []):
            cid = chunk.get("chunk_id", "")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            out.append(chunk)
    return out
