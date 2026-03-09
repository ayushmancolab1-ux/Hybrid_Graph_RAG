from __future__ import annotations

import json
from pathlib import Path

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
        with st.spinner("Running agentic retrieval graph..."):
            result = agent.invoke(question)

        st.markdown("### Answer")
        st.write(result["answer"])

        st.markdown("### Query Entities")
        st.write(result["entities"])

        st.markdown("### Rewritten Queries")
        st.write(result.get("rewritten_queries", []))

        st.markdown("### Citations")
        st.code(json.dumps(result["citations"], indent=2), language="json")

st.caption("Uses Docling parsing + pgvector semantic retrieval + knowledge graph expansion + LangGraph orchestration.")
