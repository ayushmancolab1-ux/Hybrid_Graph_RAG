from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import streamlit as st

from rag_app.config import settings
from rag_app.db import PgVectorStore
from rag_app.graph_agent import RAGAgentGraph
from rag_app.ingest import SUPPORTED_EXTENSIONS, ingest_directory


st.set_page_config(page_title="Legal Graph RAG", page_icon="⚖️", layout="wide")
st.title("Legal RAG: Hierarchical + Knowledge Graph Hybrid")


@st.cache_resource
def get_store() -> PgVectorStore:
    store = PgVectorStore()
    store.init_schema()
    return store


@st.cache_resource
def get_agent() -> RAGAgentGraph:
    return RAGAgentGraph()


store = get_store()

with st.sidebar:
    st.subheader("Index Controls")
    st.caption(f"Raw docs directory: `{settings.data_raw_dir}`")

    if "ingest_status" not in st.session_state:
        st.session_state["ingest_status"] = None

    raw_dir = Path(settings.data_raw_dir)
    available_files = []
    if raw_dir.exists():
        available_files = [p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    st.caption(f"Detected files: {len(available_files)}")

    if st.button("Ingest/Reindex Documents", use_container_width=True):
        if not available_files:
            st.session_state["ingest_status"] = {
                "kind": "warning",
                "message": f"No supported files found in {raw_dir.resolve()}",
            }
        else:
            try:
                with st.spinner("Ingesting documents and building graph..."):
                    result = ingest_directory(settings.data_raw_dir)
                st.session_state["ingest_status"] = {
                    "kind": "success",
                    "message": (
                        f"Indexed {result['documents']} docs, {result['chunks']} chunks, "
                        f"{result['relations']} relations"
                    ),
                }
                st.cache_resource.clear()
            except Exception as exc:
                st.session_state["ingest_status"] = {
                    "kind": "error",
                    "message": f"Ingestion failed: {exc}",
                }
            st.rerun()

    status = st.session_state.get("ingest_status")
    if status:
        if status["kind"] == "success":
            st.success(status["message"])
        elif status["kind"] == "warning":
            st.warning(status["message"])
        else:
            st.error(status["message"])

    stats = store.stats()
    st.metric("Documents", stats["documents"])
    st.metric("Chunks", stats["chunks"])
    st.metric("Entities", stats["entities"])
    st.metric("Relations", stats["relations"])

st.subheader("Entity-Relation Table of Contents")
toc = store.build_toc()
if not toc:
    st.info("No TOC available yet. Ingest documents from sidebar.")
else:
    with st.expander("View TOC (entity -> relation -> chunk references)", expanded=False):
        st.json(toc)

st.subheader("Ask Questions")
question = st.text_area("Query", placeholder="Ask about obligations, timelines, clauses, responsibilities...")

if st.button("Run RAG", type="primary"):
    if not question.strip():
        st.warning("Enter a question.")
    elif not settings.openai_api_key:
        st.error("OPENAI_API_KEY is missing in environment.")
    else:
        agent = get_agent()
        with st.spinner("Running retrieval pipeline..."):
            start = perf_counter()
            prepared = agent.prepare(question)

        st.markdown("### Answer")
        with st.spinner("Streaming answer..."):
            streamed_answer = st.write_stream(agent.stream_answer(prepared))
        result = agent.finalize_streamed_answer(str(streamed_answer or ""), prepared)
        elapsed = perf_counter() - start

        st.caption(f"Response time: {elapsed:.2f} seconds")
        st.caption(
            f"Scope: {result.get('scope', 'narrow')} | "
            f"Entity confidence: {result.get('entity_confidence', 0.0):.2f}"
        )

        st.markdown("### Query Entities")
        st.write(result["entities"])

        st.markdown("### Rewritten Queries")
        st.write(result.get("rewritten_queries", []))

        st.markdown("### Citations")
        st.code(json.dumps(result["citations"], indent=2), language="json")

        st.markdown("### Retrieval Stats")
        st.json(result.get("retrieval_stats", {}))

        if result.get("scope") == "broad":
            st.markdown("### Broad Retrieval Plan")
            st.json(result.get("subqueries", []))
            with st.expander("Sub-query Summaries", expanded=False):
                st.json(result.get("sub_summaries", []))

        st.markdown("### Chunks Used In Final Answer")
        used_chunks = result.get("used_chunks", [])
        if not used_chunks:
            st.info("No cited chunks found in final answer.")
        else:
            for chunk in used_chunks:
                sources = ",".join(chunk.get("retrieval_sources", [])) or "unknown"
                title = (
                    f"{chunk['chunk_id']} | {chunk['doc_name']} | {chunk['section']} | "
                    f"score={chunk.get('score', 0):.3f} | source={sources}"
                )
                with st.expander(title, expanded=False):
                    st.caption(
                        "Source scores: "
                        + json.dumps(chunk.get("source_scores", {}), ensure_ascii=False)
                    )
                    st.write(chunk["text"])

        st.markdown("### All Retrieved Chunks")
        retrieved_chunks = result.get("retrieved_chunks", [])
        if not retrieved_chunks:
            st.info("No chunks retrieved.")
        else:
            for idx, chunk in enumerate(retrieved_chunks, start=1):
                sources = ",".join(chunk.get("retrieval_sources", [])) or "unknown"
                title = (
                    f"{idx}. {chunk['chunk_id']} | {chunk['doc_name']} | {chunk['section']} | "
                    f"score={chunk.get('score', 0):.3f} | source={sources}"
                )
                with st.expander(title, expanded=False):
                    st.caption(
                        "Source scores: "
                        + json.dumps(chunk.get("source_scores", {}), ensure_ascii=False)
                    )
                    st.write(chunk["text"])

st.caption("Uses Docling parsing + pgvector semantic retrieval + knowledge graph expansion + LangGraph orchestration.")
