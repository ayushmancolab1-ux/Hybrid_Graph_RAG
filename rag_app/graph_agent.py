from __future__ import annotations

import re
from collections.abc import Generator
from typing import Any, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from rag_app.config import settings
from rag_app.nlp import extract_query_entities, rewrite_query_variants
from rag_app.retrieval import HybridRetriever, build_context


class AgentState(TypedDict, total=False):
    question: str
    rewritten_queries: list[str]
    entities: list[str]
    is_enumeration: bool
    context: str
    citations: list[dict[str, str]]
    retrieved_chunks: list[dict[str, Any]]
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
        graph.add_node("extract_entities", self.extract_entities)
        graph.add_node("retrieve_context", self.retrieve_context)
        graph.add_node("answer", self.answer)

        graph.add_edge(START, "rewrite_query")
        graph.add_edge("rewrite_query", "extract_entities")
        graph.add_edge("extract_entities", "retrieve_context")
        graph.add_edge("retrieve_context", "answer")
        graph.add_edge("answer", END)

        return graph.compile()

    def rewrite_query(self, state: AgentState) -> AgentState:
        question = state["question"]
        rewritten = rewrite_query_variants(question)
        is_enumeration = _is_enumeration_query(question)
        return {**state, "rewritten_queries": rewritten, "is_enumeration": is_enumeration}

    def extract_entities(self, state: AgentState) -> AgentState:
        question = state["question"]
        rewritten = state.get("rewritten_queries", [])
        entity_source = " ".join([question] + rewritten[:1]).strip()
        entities = extract_query_entities(entity_source)
        return {**state, "entities": entities}

    def retrieve_context(self, state: AgentState) -> AgentState:
        question = state["question"]
        rewritten = state.get("rewritten_queries", [])
        entities = state.get("entities", [])
        is_enumeration = state.get("is_enumeration", False)
        bundle = self.retriever.retrieve(
            question,
            entities,
            rewritten,
            expand_for_enumeration=is_enumeration,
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
        retrieved_chunks = [
            {
                "chunk_id": c.chunk_id,
                "doc_name": c.doc_name,
                "section": c.section,
                "text": c.text,
                "score": c.score,
                "retrieval_sources": bundle.retrieval_diagnostics.get(c.chunk_id, {}).get("sources", []),
                "source_scores": {
                    "semantic": bundle.retrieval_diagnostics.get(c.chunk_id, {}).get("semantic_score", 0.0),
                    "graph": bundle.retrieval_diagnostics.get(c.chunk_id, {}).get("graph_score", 0.0),
                    "lexical": bundle.retrieval_diagnostics.get(c.chunk_id, {}).get("lexical_score", 0.0),
                },
            }
            for c in bundle.chunks
        ]
        return {**state, "context": context, "citations": citations, "retrieved_chunks": retrieved_chunks}

    def answer(self, state: AgentState) -> AgentState:
        question = state["question"]
        context = state.get("context", "")
        is_enumeration = state.get("is_enumeration", False)

        if _is_overbroad_question(question):
            return {
                **state,
                "answer": (
                    "The Bharatiya Nyaya Sanhita, 2023 contains a large number of provisions across many "
                    "chapters and sections, so it is not practical to define all of them in one response. "
                    "Please specify the section, chapter, or topic you want explained, such as definitions, "
                    "punishments, offences against the body, offences against property, or general exceptions."
                ),
            }

        if not context:
            return {
                **state,
                "answer": "I could not find relevant context in the indexed documents.",
            }

        messages = _build_messages(question, context, is_enumeration)
        response = self.llm.invoke(messages)
        answer_text = response.content if isinstance(response.content, str) else str(response.content)
        answer_text = _sanitize_citations(answer_text, state.get("citations", []))

        return {**state, "answer": answer_text}

    def invoke(self, question: str) -> dict[str, Any]:
        prepared = self.prepare(question)
        state_with_answer = self.answer(prepared)
        return self._format_result(state_with_answer)

    def prepare(self, question: str) -> AgentState:
        state: AgentState = {"question": question}
        state = self.rewrite_query(state)
        state = self.extract_entities(state)
        state = self.retrieve_context(state)
        return state

    def stream_answer(self, prepared_state: AgentState) -> Generator[str, None, None]:
        question = prepared_state["question"]
        context = prepared_state.get("context", "")
        is_enumeration = prepared_state.get("is_enumeration", False)
        messages = _build_messages(question, context, is_enumeration)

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
            "rewritten_queries": state.get("rewritten_queries", []),
            "entities": state.get("entities", []),
            "citations": citations,
            "retrieved_chunks": retrieved_chunks,
            "used_chunks": used_chunks,
        }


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


def _is_overbroad_question(question: str) -> bool:
    q = question.lower().strip()
    patterns = [
        r"\bdefine all\b",
        r"\ball provisions\b",
        r"\ball sections\b",
        r"\bentire bns\b",
        r"\bcomplete bns\b",
        r"\bevery provision\b",
        r"\bexplain all\b",
    ]
    return ("bns" in q or "bharatiya nyaya sanhita" in q) and any(re.search(p, q) for p in patterns)


def _build_messages(question: str, context: str, is_enumeration: bool) -> list[tuple[str, str]]:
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
