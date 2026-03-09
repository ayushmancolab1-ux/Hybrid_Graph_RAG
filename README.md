# Legal RAG (Hierarchical + Knowledge Graph Hybrid)

Fast legal-document RAG with:
- Docling-first parsing
- Hierarchical section chunking
- Entity-relation graph extraction
- `pgvector` semantic search in Postgres
- LangGraph orchestration (semantic + graph retrieval)
- FastAPI service (primary backend)
- Streamlit UI (optional)

## What Happens In The Code
1. Files in `data/raw/` are parsed via Docling (with PDF/DOCX/text fallback).
2. Parsed text is split by headings/sections and chunked with overlap.
3. Ollama embeddings are generated for each chunk.
4. Chunks + embeddings are stored in Postgres using `pgvector`.
5. OpenAI LLM extracts entity-relation triples from chunks and stores a graph.
6. A TOC is built as `entity -> relation -> references (chunk/doc/section)`.
7. Query pipeline (LangGraph):
   - Extract query entities
   - Retrieve semantic matches from pgvector
   - Expand with graph-connected chunks
   - Generate grounded answer with chunk citations

## Why Docker Is Used
Docker is only for running Postgres + `pgvector` quickly and consistently.
- It avoids local Postgres installation/version issues.
- Everyone gets the same database environment.
- You can reset/recreate easily.

You do **not** have to use Docker if you already have Postgres with `pgvector` installed. Just set `POSTGRES_DSN` to your DB.

## Setup

### 1) Start Postgres + pgvector (Docker option)
```bash
docker compose up -d
```

### 2) Install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3) Configure env
```bash
cp .env.example .env
```
Set at least:
- `OPENAI_API_KEY`
- `POSTGRES_DSN` (default matches docker compose)
- `OLLAMA_EMBED_MODEL` and ensure Ollama is running locally

### 4) Load embedding model in Ollama
```bash
ollama pull nomic-embed-text
```

### 5) Add docs
Put legal docs (`.pdf`, `.docx`, `.md`, `.txt`) in `data/raw/`.

## Run FastAPI (recommended)
```bash
uvicorn rag_app.api:app --reload --port 8000
```

### API Endpoints
- `GET /health`
- `GET /stats`
- `POST /ingest`
- `GET /toc`
- `POST /ask` with JSON body:
```json
{
  "question": "What are termination obligations in the agreement?"
}
```

## Run Streamlit (optional)
```bash
streamlit run app.py
```

## Key Files
- `rag_app/api.py`: FastAPI layer
- `rag_app/ingest.py`: parsing/chunking/embedding/indexing
- `rag_app/db.py`: pgvector schema + retrieval SQL
- `rag_app/retrieval.py`: hybrid ranking
- `rag_app/graph_agent.py`: LangGraph query orchestration
- `rag_app/nlp.py`: entity/relation extraction
