from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Iterable

import psycopg
from pgvector.psycopg import register_vector

from rag_app.config import settings
from rag_app.models import ChunkRecord, EntityRelation, RetrievedChunk


class PgVectorStore:
    def __init__(self, dsn: str | None = None, embedding_dim: int | None = None) -> None:
        self.dsn = dsn or settings.postgres_dsn
        self.embedding_dim = embedding_dim or settings.embedding_dim

    @contextmanager
    def connection(self):
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            register_vector(conn)
            yield conn

    def init_schema(self) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        id BIGSERIAL PRIMARY KEY,
                        doc_name TEXT UNIQUE NOT NULL,
                        source_path TEXT NOT NULL,
                        ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS chunks (
                        chunk_id TEXT PRIMARY KEY,
                        doc_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                        doc_name TEXT NOT NULL,
                        section TEXT NOT NULL,
                        parent_section TEXT,
                        text TEXT NOT NULL,
                        embedding VECTOR({self.embedding_dim}) NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS entities (
                        entity_id TEXT PRIMARY KEY,
                        label TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chunk_entities (
                        chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
                        entity_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
                        PRIMARY KEY (chunk_id, entity_id)
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS relations (
                        id BIGSERIAL PRIMARY KEY,
                        subject_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
                        relation TEXT NOT NULL,
                        object_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
                        chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS relation_toc (
                        subject_id TEXT NOT NULL,
                        relation TEXT NOT NULL,
                        object_id TEXT NOT NULL,
                        chunk_id TEXT NOT NULL,
                        doc_name TEXT NOT NULL,
                        section TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS chunks_embedding_ivfflat_idx
                    ON chunks USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100)
                    """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS chunk_entities_entity_idx ON chunk_entities(entity_id)"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS relations_subject_idx ON relations(subject_id)"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS relations_object_idx ON relations(object_id)"
                )
                cur.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS relation_toc_unique_idx
                    ON relation_toc(subject_id, relation, object_id, chunk_id)
                    """
                )

    def upsert_document(self, doc_name: str, source_path: str) -> int:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM relation_toc WHERE doc_name = %s", (doc_name,))
                cur.execute("DELETE FROM documents WHERE doc_name = %s", (doc_name,))
                cur.execute(
                    """
                    INSERT INTO documents (doc_name, source_path)
                    VALUES (%s, %s)
                    RETURNING id
                    """,
                    (doc_name, source_path),
                )
                row = cur.fetchone()
                if not row:
                    raise RuntimeError(f"Failed to insert document {doc_name}")
                return int(row[0])

    def insert_chunks(
        self,
        doc_id: int,
        chunks: Iterable[ChunkRecord],
        embeddings: list[list[float]],
    ) -> None:
        rows = []
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            rows.append(
                (
                    chunk.chunk_id,
                    doc_id,
                    chunk.doc_name,
                    chunk.section,
                    chunk.parent_section,
                    chunk.text,
                    embedding,
                )
                )

        if not rows:
            return

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, doc_name, section, parent_section, text, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    rows,
                )

    def insert_graph(self, relations: list[EntityRelation]) -> None:
        if not relations:
            return

        entities = set()
        for rel in relations:
            entities.add(rel.subject)
            entities.add(rel.object)

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO entities (entity_id, label)
                    VALUES (%s, %s)
                    ON CONFLICT (entity_id) DO UPDATE SET label = EXCLUDED.label
                    """,
                    [(e.lower(), e) for e in entities],
                )

                cur.executemany(
                    """
                    INSERT INTO chunk_entities (chunk_id, entity_id)
                    VALUES (%s, %s)
                    ON CONFLICT DO NOTHING
                    """,
                    [(rel.chunk_id, rel.subject.lower()) for rel in relations]
                    + [(rel.chunk_id, rel.object.lower()) for rel in relations],
                )

                cur.executemany(
                    """
                    INSERT INTO relations (subject_id, relation, object_id, chunk_id)
                    VALUES (%s, %s, %s, %s)
                    """,
                    [
                        (
                            rel.subject.lower(),
                            rel.relation,
                            rel.object.lower(),
                            rel.chunk_id,
                        )
                        for rel in relations
                    ],
                )

                cur.executemany(
                    """
                    INSERT INTO relation_toc (subject_id, relation, object_id, chunk_id, doc_name, section)
                    SELECT %s, %s, %s, c.chunk_id, c.doc_name, c.section
                    FROM chunks c
                    WHERE c.chunk_id = %s
                    ON CONFLICT DO NOTHING
                    """,
                    [
                        (
                            rel.subject.lower(),
                            rel.relation,
                            rel.object.lower(),
                            rel.chunk_id,
                        )
                        for rel in relations
                    ],
                )

    def semantic_search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        vector_literal = "[" + ",".join(str(float(x)) for x in query_embedding) + "]"
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chunk_id, doc_name, section, text, 1 - (embedding <=> %s::vector) AS score
                    FROM chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vector_literal, vector_literal, top_k),
                )
                rows = cur.fetchall()

        return [
            RetrievedChunk(
                chunk_id=row[0],
                doc_name=row[1],
                section=row[2],
                text=row[3],
                score=float(row[4] or 0.0),
            )
            for row in rows
        ]

    def graph_search(self, entities: list[str], top_k: int) -> list[RetrievedChunk]:
        if not entities:
            return []

        entity_ids = [e.lower() for e in entities]
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    WITH direct_entities AS (
                        SELECT UNNEST(%s::text[]) AS entity_id
                    ),
                    expanded_entities AS (
                        SELECT entity_id FROM direct_entities
                        UNION
                        SELECT r.object_id
                        FROM relations r
                        JOIN direct_entities d ON r.subject_id = d.entity_id
                        UNION
                        SELECT r.subject_id
                        FROM relations r
                        JOIN direct_entities d ON r.object_id = d.entity_id
                    ),
                    matched AS (
                        SELECT DISTINCT r.chunk_id
                        FROM relations r
                        JOIN expanded_entities e
                          ON r.subject_id = e.entity_id OR r.object_id = e.entity_id
                    )
                    SELECT c.chunk_id, c.doc_name, c.section, c.text,
                           COUNT(*)::float AS score
                    FROM chunks c
                    JOIN relations r ON r.chunk_id = c.chunk_id
                    JOIN matched m ON m.chunk_id = c.chunk_id
                    GROUP BY c.chunk_id, c.doc_name, c.section, c.text
                    ORDER BY score DESC
                    LIMIT %s
                    """,
                    (entity_ids, top_k),
                )
                rows = cur.fetchall()

        return [
            RetrievedChunk(
                chunk_id=row[0],
                doc_name=row[1],
                section=row[2],
                text=row[3],
                score=float(row[4]),
            )
            for row in rows
        ]

    def lexical_search(self, query: str, terms: list[str], top_k: int) -> list[RetrievedChunk]:
        query_lower = query.lower().strip()
        phrase_pattern = f"%{query_lower}%"
        clean_terms = [t.lower().strip() for t in terms if t and t.strip()]
        if not clean_terms:
            clean_terms = [w for w in query_lower.split() if len(w) > 2]
        if not clean_terms:
            return []

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    WITH tokens AS (
                      SELECT DISTINCT UNNEST(%s::text[]) AS token
                    ),
                    scored AS (
                      SELECT
                        c.chunk_id,
                        c.doc_name,
                        c.section,
                        c.text,
                        SUM(CASE WHEN lower(c.text) LIKE ('%%' || t.token || '%%') THEN 1 ELSE 0 END)::float AS overlap_score
                      FROM chunks c
                      CROSS JOIN tokens t
                      GROUP BY c.chunk_id, c.doc_name, c.section, c.text
                    )
                    SELECT
                        s.chunk_id,
                        s.doc_name,
                        s.section,
                        s.text,
                        (
                          ts_rank_cd(
                            to_tsvector('english', s.text),
                            websearch_to_tsquery('english', %s)
                          )
                          + CASE WHEN lower(s.text) LIKE %s THEN 0.5 ELSE 0 END
                          + s.overlap_score * 0.45
                        )::float AS score
                    FROM scored s
                    WHERE
                      s.overlap_score > 0
                      OR to_tsvector('english', s.text) @@ websearch_to_tsquery('english', %s)
                      OR lower(s.text) LIKE %s
                    ORDER BY score DESC
                    LIMIT %s
                    """,
                    (clean_terms, query, phrase_pattern, query, phrase_pattern, top_k),
                )
                rows = cur.fetchall()

        return [
            RetrievedChunk(
                chunk_id=row[0],
                doc_name=row[1],
                section=row[2],
                text=row[3],
                score=float(row[4] or 0.0),
            )
            for row in rows
        ]

    def build_toc(self) -> dict[str, Any]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT subject_id, relation, object_id, chunk_id, doc_name, section
                    FROM relation_toc
                    ORDER BY subject_id, relation, object_id
                    """
                )
                rows = cur.fetchall()

        toc: dict[str, Any] = {}
        for subject_id, relation, object_id, chunk_id, doc_name, section in rows:
            node = toc.setdefault(subject_id, {})
            rel_list = node.setdefault(relation, [])
            rel_list.append(
                {
                    "entity": object_id,
                    "chunk_id": chunk_id,
                    "doc_name": doc_name,
                    "section": section,
                }
            )
        return toc

    def export_toc_json(self, path: str) -> None:
        payload = self.build_toc()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def stats(self) -> dict[str, int]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM documents")
                documents = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM chunks")
                chunks = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM entities")
                entities = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM relations")
                relations = int(cur.fetchone()[0])
        return {
            "documents": documents,
            "chunks": chunks,
            "entities": entities,
            "relations": relations,
        }
