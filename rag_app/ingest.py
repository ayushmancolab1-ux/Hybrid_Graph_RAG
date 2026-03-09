from __future__ import annotations

import hashlib
from pathlib import Path

from rag_app.config import settings
from rag_app.db import PgVectorStore
from rag_app.embeddings import get_embedding_client
from rag_app.logging_utils import get_logger
from rag_app.models import ChunkRecord
from rag_app.nlp import extract_relations
from rag_app.parsers import chunk_text, read_document_docling_first, split_into_sections


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".md", ".txt"}
logger = get_logger("rag_app.ingest")


def ingest_directory(raw_dir: Path | None = None) -> dict[str, int]:
    raw_path = raw_dir or settings.data_raw_dir
    raw_path.mkdir(parents=True, exist_ok=True)
    logger.info("Starting ingestion run: raw_dir=%s", raw_path.resolve())

    files = [p for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    files.sort()
    logger.info("Discovered supported files: count=%s", len(files))

    store = PgVectorStore()
    store.init_schema()
    logger.info("Database schema checked/initialized")

    embedder = get_embedding_client()
    logger.info("Embedding client initialized: model=%s", settings.ollama_embed_model)

    total_docs = 0
    total_chunks = 0
    total_relations = 0

    for path in files:
        stats = _ingest_one(path, store, embedder)
        total_docs += 1
        total_chunks += stats["chunks"]
        total_relations += stats["relations"]
        logger.info(
            "Completed document: doc=%s chunks=%s relations=%s",
            path.name,
            stats["chunks"],
            stats["relations"],
        )

    settings.toc_path.parent.mkdir(parents=True, exist_ok=True)
    store.export_toc_json(str(settings.toc_path))
    logger.info("TOC exported: path=%s", settings.toc_path.resolve())
    logger.info(
        "Ingestion finished: documents=%s chunks=%s relations=%s",
        total_docs,
        total_chunks,
        total_relations,
    )

    return {"documents": total_docs, "chunks": total_chunks, "relations": total_relations}


def _ingest_one(path: Path, store: PgVectorStore, embedder) -> dict[str, int]:
    doc_name = path.name
    logger.info("Ingesting document: doc=%s", doc_name)
    doc_id = store.upsert_document(doc_name=doc_name, source_path=str(path.resolve()))
    logger.info("Document row upserted: doc=%s doc_id=%s", doc_name, doc_id)

    text = read_document_docling_first(path)
    logger.info("Document parsed: doc=%s chars=%s", doc_name, len(text))
    sections = split_into_sections(text)
    logger.info("Sections created: doc=%s sections=%s", doc_name, len(sections))

    chunks: list[ChunkRecord] = []
    for sec_idx, (section, content, parent_section) in enumerate(sections, start=1):
        part_chunks = chunk_text(content, settings.chunk_size, settings.chunk_overlap)
        logger.info(
            "Chunking section: doc=%s section_index=%s section_title=%s chars=%s chunks=%s",
            doc_name,
            sec_idx,
            section,
            len(content),
            len(part_chunks),
        )
        for part_idx, part in enumerate(part_chunks, start=1):
            chunk_id = _make_chunk_id(doc_name, sec_idx, part_idx)
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc_name=doc_name,
                    section=section,
                    parent_section=parent_section,
                    text=part,
                )
            )

    logger.info("Total chunks prepared: doc=%s chunks=%s", doc_name, len(chunks))
    logger.info("Embedding chunks: doc=%s", doc_name)
    embeddings = embedder.embed_documents([c.text for c in chunks]) if chunks else []
    logger.info("Embeddings complete: doc=%s vectors=%s", doc_name, len(embeddings))
    store.insert_chunks(doc_id=doc_id, chunks=chunks, embeddings=embeddings)
    logger.info("Chunks inserted into pgvector: doc=%s", doc_name)

    relations = []
    for idx, chunk in enumerate(chunks, start=1):
        _, chunk_relations = extract_relations(chunk.text, chunk.chunk_id)
        relations.extend(chunk_relations)
        logger.info(
            "Relation extraction: doc=%s chunk=%s/%s chunk_id=%s found_relations=%s",
            doc_name,
            idx,
            len(chunks),
            chunk.chunk_id,
            len(chunk_relations),
        )
    store.insert_graph(relations)
    logger.info("Graph rows inserted: doc=%s relations=%s", doc_name, len(relations))

    return {"chunks": len(chunks), "relations": len(relations)}


def _make_chunk_id(doc_name: str, sec_idx: int, part_idx: int) -> str:
    raw = f"{doc_name}:{sec_idx}:{part_idx}".encode("utf-8")
    digest = hashlib.md5(raw, usedforsecurity=False).hexdigest()[:12]
    return f"chk_{digest}"
