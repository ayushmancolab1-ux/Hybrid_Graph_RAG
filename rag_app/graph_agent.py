from __future__ import annotations

import re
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
        return {**state, "context": context, "citations": citations}

    def answer(self, state: AgentState) -> AgentState:
        question = state["question"]
        context = state.get("context", "")
        is_enumeration = state.get("is_enumeration", False)

        if not context:
            return {
                **state,
                "answer": "I could not find relevant context in the indexed documents.",
            }

        system = (
            "You are a legal RAG assistant. Answer only from provided context. "
            "If unsure, say information is not present. Cite chunk ids inline like [chk_xxx]."
        )
        if is_enumeration:
            system += (
                " For count/list questions, enumerate all unique offences/provisions visible in context, "
                "then provide the final count."
            )
        user = f"Question: {question}\n\nContext:\n{context}"

        response = self.llm.invoke([("system", system), ("human", user)])
        answer_text = response.content if isinstance(response.content, str) else str(response.content)

        return {**state, "answer": answer_text}

    def invoke(self, question: str) -> dict[str, Any]:
        result = self.graph.invoke({"question": question})
        return {
            "answer": result.get("answer", ""),
            "rewritten_queries": result.get("rewritten_queries", []),
            "entities": result.get("entities", []),
            "citations": result.get("citations", []),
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
