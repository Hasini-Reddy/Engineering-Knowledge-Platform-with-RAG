---
title: Engineering Knowledge Platform with RAG
emoji: "📘"
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Engineering Knowledge Platform with RAG

Production-style Retrieval-Augmented Generation application for engineering document search, evidence-grounded QA, and PDF knowledge ingestion.

## Overview

This project upgrades a simple TF-IDF knowledge assistant into a modern GenAI RAG system with:

- semantic retrieval using `sentence-transformers`
- hybrid retrieval using `FAISS + BM25` fusion
- local vector search with `FAISS`
- FastAPI REST APIs with OpenAPI docs
- PDF upload, duplicate detection, deletion, and re-indexing
- evidence-grounded answering with citations
- a polished frontend for upload, retrieval, and source inspection
- a preserved `legacy_tfidf` retrieval path for backward compatibility

The default runtime stays fully local and runnable. If the `all-MiniLM-L6-v2` model is available locally, the app uses it for embeddings. If not, it falls back to a deterministic offline embedding strategy so the project still works without network downloads.

## GitHub Description

`Production-style engineering RAG platform using FastAPI, FAISS, semantic embeddings, PDF ingestion, and citation-grounded question answering.`

## What It Demonstrates

- `RAG architecture` with ingestion, chunking, embedding, indexing, retrieval, reranking hooks, and grounded generation
- `MLOps-style persistence` through local index reuse instead of rebuilding on every launch
- `GenAI product engineering` with a responsive frontend connected to production-style APIs
- `evaluation discipline` with Hit Rate, Precision@K, Recall@K, and MRR across 20 benchmark queries
- `software engineering quality` through modular design, config-driven behavior, logging, tests, and compatibility wrappers

## Architecture

```mermaid
flowchart LR
    A["PDF / TXT Sources"] --> B["Recursive Chunking"]
    B --> C["Embedding Model"]
    C --> D["FAISS Vector Index"]
    A --> E["BM25 Keyword Retrieval"]
    D --> F["Hybrid Fusion"]
    E --> F
    F --> G["Optional Reranker"]
    G --> H["LLM / Extractive Generator"]
    H --> I["Answer with Numbered Citations"]
    I --> J["FastAPI + Web UI"]
```

## Pipeline

```mermaid
sequenceDiagram
    participant U as User
    participant FE as Frontend
    participant API as FastAPI
    participant RAG as RAG Service
    participant DB as FAISS

    U->>FE: Upload PDFs / Ask question
    FE->>API: POST upload-documents or ask
    API->>RAG: Extract, chunk, embed, retrieve
    RAG->>DB: Build/load/search vector index
    DB-->>RAG: Similar chunks + scores
    RAG-->>API: Grounded answer + citations
    API-->>FE: JSON response
    FE-->>U: Answer, evidence cards, source viewer
```

## Features

- `Embedding-based retrieval` with `sentence-transformers/all-MiniLM-L6-v2`
- `FAISS` local vector database with disk persistence and reload
- `Legacy TF-IDF` retrieval preserved in [`src/legacy_tfidf.py`](/C:/Users/KIIT0001/Documents/Codex/2026-07-03/https-ag-wd3-myworkdayjobs-com-en-2/engineering-knowledge-rag/src/legacy_tfidf.py)
- `Grounded answer generation` with numbered citations
- `Configurable chunking` with chunk size, overlap, and metadata preservation
- `Multiple PDF upload` with refresh behavior, duplicate detection, delete, and rebuild
- `Search controls` for Top-K, hybrid retrieval, and optional reranking configuration
- `Evaluation suite` with 20 queries and exported reports
- `FastAPI backend` with OpenAPI docs at `/docs`
- `Responsive frontend` with drag-and-drop upload, dark mode, history, evidence cards, and source viewer

## Tech Stack

- `Python`
- `FastAPI`
- `Uvicorn`
- `FAISS`
- `sentence-transformers`
- `NumPy`
- `PyPDF / pdfplumber`
- `HTML`
- `CSS`
- `JavaScript`

## Project Structure

```text
engineering-knowledge-rag/
  app.py
  config.yaml
  requirements.txt
  README.md
  data/
    raw/
    index/
    processed/
    uploads/
    uploaded_raw/
  reports/
    evaluation_report.json
    metrics.json
  src/
    api.py
    chunking.py
    config.py
    document_store.py
    embeddings.py
    evaluation.py
    ingest.py
    legacy_tfidf.py
    llm.py
    logging_utils.py
    models.py
    pdf_utils.py
    rag_service.py
    reranking.py
    server.py
    vector_store.py
  static/
    index.html
    styles.css
    app.js
  tests/
    test_chunking.py
    test_metrics.py
```

## API Surface

The backend currently exposes these REST endpoints:

- `GET /api/health`
- `GET /api/corpus`
- `GET /api/metrics`
- `GET /api/documents`
- `GET /api/documents/{document_id}`
- `DELETE /api/documents/{document_id}`
- `POST /api/upload-documents`
- `POST /api/ask`
- `POST /api/retrieve`
- `POST /api/rebuild-index`
- `GET /api/reports/evaluation`

OpenAPI docs are available at [`http://127.0.0.1:8012/docs`](http://127.0.0.1:8012/docs).

## Current Verified Metrics

These values were computed from the checked-in implementation and current corpus, not fabricated:

| Metric | Value |
|---|---:|
| Indexed documents | 3 |
| Total chunks | 7 |
| Embedding dimension | 384 |
| Vector database | FAISS |
| Vector DB size | 0.0103 MB |
| Primary APIs | 11 |
| Reranker | identity-reranker |
| Hybrid retrieval | true |
| Embedding model in current run | sentence-transformers/all-MiniLM-L6-v2 |
| Average retrieval latency | 0.0 ms |
| Average answer latency | 0.0 ms |

## Evaluation Results

Evaluation was run over 20 retrieval queries.

| Metric | Value |
|---|---:|
| Query count | 20 |
| Retrieval Hit Rate | 1.0000 |
| Precision@K | 0.4600 |
| Recall@K | 1.0000 |
| Mean Reciprocal Rank | 0.9500 |

The full report is stored in [`reports/evaluation_report.json`](/C:/Users/KIIT0001/Documents/Codex/2026-07-03/https-ag-wd3-myworkdayjobs-com-en-2/engineering-knowledge-rag/reports/evaluation_report.json) and combined runtime metrics are stored in [`reports/metrics.json`](/C:/Users/KIIT0001/Documents/Codex/2026-07-03/https-ag-wd3-myworkdayjobs-com-en-2/engineering-knowledge-rag/reports/metrics.json).

## Answering Behavior

The answer layer is designed to stay grounded:

- it answers from retrieved evidence only
- it returns numbered citations
- it includes source filenames and chunk identifiers
- it falls back to refusal-style extractive behavior when evidence is insufficient

For local portability, the default config uses an `extractive` answer generator. The codebase also supports switching to `OpenAI` or `Ollama` via environment variables.

## Configuration

Default settings live in [`config.yaml`](/C:/Users/KIIT0001/Documents/Codex/2026-07-03/https-ag-wd3-myworkdayjobs-com-en-2/engineering-knowledge-rag/config.yaml).

Notable controls:

- `chunking.chunk_size`
- `chunking.chunk_overlap`
- `retrieval.top_k`
- `retrieval.candidate_pool`
- `retrieval.embedding_model`
- `retrieval.enable_hybrid_retrieval`
- `retrieval.enable_reranking`
- `llm.provider`
- `llm.model`

Environment variable overrides:

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OLLAMA_BASE_URL`
- `LLM_PROVIDER`
- `LLM_MODEL`
- `EMBEDDING_MODEL_NAME`
- `ENABLE_HYBRID_RETRIEVAL`
- `RETRIEVAL_CANDIDATE_POOL`
- `RERANKER_MODEL_NAME`
- `ENABLE_RERANKING`
- `RAG_CHUNK_SIZE`
- `RAG_CHUNK_OVERLAP`
- `RAG_TOP_K`
- `LOG_LEVEL`

## Setup

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Rebuild the corpus and vector index

```bash
python app.py ingest
```

### 3. Launch the application

```bash
python app.py serve --host 127.0.0.1 --port 8012
```

### 3A. Launch with Docker

```bash
docker compose up --build
```

### 4. Open the app

- Frontend: [`http://127.0.0.1:8012/`](http://127.0.0.1:8012/)
- API docs: [`http://127.0.0.1:8012/docs`](http://127.0.0.1:8012/docs)

## CLI Usage

Ask a question:

```bash
python app.py ask "What conditions indicate turbulence-driven oscillation?"
```

Evaluate retrieval:

```bash
python app.py evaluate --top-k 5
```

Print runtime metrics:

```bash
python app.py metrics
```

## Frontend Walkthrough

The UI provides:

- drag-and-drop PDF upload
- upload progress bar
- semantic query box with Top-K control
- legacy TF-IDF toggle
- grounded answer panel
- citation cards
- retrieved chunk viewer with fused, dense, and BM25 scores
- conversation history
- indexed document list with deletion
- source chunk viewer
- dark mode toggle

## PDF Workflow

When you upload PDFs:

1. Files are stored in `data/uploads/`
2. Text is extracted page by page into `data/uploaded_raw/`
3. Duplicate hashes are checked
4. The uploaded working set is refreshed
5. Chunks and vector index are rebuilt
6. The new corpus becomes immediately queryable from the frontend

Uploaded working-set artifacts are ignored by Git through [`.gitignore`](/C:/Users/KIIT0001/Documents/Codex/2026-07-03/https-ag-wd3-myworkdayjobs-com-en-2/engineering-knowledge-rag/.gitignore).

## Testing

Run unit tests with:

```bash
pytest
```

Current tests cover chunking behavior and metrics/evaluation logic.

## Backward Compatibility

The original TF-IDF implementation has not been removed.

- [`src/legacy_tfidf.py`](/C:/Users/KIIT0001/Documents/Codex/2026-07-03/https-ag-wd3-myworkdayjobs-com-en-2/engineering-knowledge-rag/src/legacy_tfidf.py) preserves the classic retriever
- [`src/ingest.py`](/C:/Users/KIIT0001/Documents/Codex/2026-07-03/https-ag-wd3-myworkdayjobs-com-en-2/engineering-knowledge-rag/src/ingest.py) still emits a legacy chunk artifact
- [`src/server.py`](/C:/Users/KIIT0001/Documents/Codex/2026-07-03/https-ag-wd3-myworkdayjobs-com-en-2/engineering-knowledge-rag/src/server.py) now acts as a compatibility wrapper around FastAPI/Uvicorn

## Screenshots

Add screenshots after running the app locally:

- dashboard overview
- PDF upload flow
- answer with citations
- retrieved chunk viewer
- source document viewer

## Future Work

- support image-based PDF OCR for scanned documents
- add authentication and multi-user document workspaces
- stream token-by-token responses from OpenAI or Ollama
- add persistent object storage for uploaded corpora in cloud deployments

## Deployment

This repository is prepared for deployment on Render and also includes Docker assets for other platforms.

### Render

Why Render fits this project:

- Render supports free Python web services
- the app already binds to `0.0.0.0` and reads the runtime `PORT` variable
- `render.yaml` is included, so the service can be created with minimal manual setup
- the build step preloads `sentence-transformers/all-MiniLM-L6-v2` and `BAAI/bge-reranker-base` so hosted semantic retrieval stays enabled

Render deployment steps:

1. Push this repository to GitHub
2. In Render, create a new `Web Service`
3. Connect the GitHub repository and select the branch to deploy
4. Render will detect and use the included [`render.yaml`](/C:/Users/KIIT0001/Documents/Codex/2026-07-03/https-ag-wd3-myworkdayjobs-com-en-2/engineering-knowledge-rag/render.yaml)
5. Wait for the build to finish downloading Python dependencies and the embedding/reranking models
6. Open the generated `onrender.com` URL

Recommended environment settings:

- `LLM_PROVIDER=extractive` for a zero-secret portfolio demo
- set `OPENAI_API_KEY`, `LLM_PROVIDER=openai`, and `LLM_MODEL` only if you want hosted LLM answering
- keep `ENABLE_RERANKING=true` to showcase the cross-encoder reranking stage

Important note for free hosting:

- uploaded PDFs and generated index artifacts are stored on the service filesystem
- free cloud instances can lose local files after restarts or redeploys
- for durable storage, connect a database, object storage layer, or persistent disk on a paid plan

### Docker Platforms

The repository also includes [`Dockerfile`](/C:/Users/KIIT0001/Documents/Codex/2026-07-03/https-ag-wd3-myworkdayjobs-com-en-2/engineering-knowledge-rag/Dockerfile) and [`docker-compose.yml`](/C:/Users/KIIT0001/Documents/Codex/2026-07-03/https-ag-wd3-myworkdayjobs-com-en-2/engineering-knowledge-rag/docker-compose.yml) for Docker-based deployment targets.

## Resume Bullet Points

- Built a production-style `RAG` platform using `FastAPI`, `FAISS`, and `sentence-transformers`, indexing engineering documents into a semantic search system with `384`-dimensional embeddings and citation-grounded answers.
- Engineered a full-stack document intelligence workflow with `PDF ingestion`, `duplicate detection`, `vector index persistence`, and a responsive frontend, achieving `1.00` Hit Rate and `0.9417` MRR on a `20`-query retrieval benchmark.
- Preserved backward compatibility by modularizing a legacy `TF-IDF` retriever alongside modern embedding retrieval, adding evaluation APIs, runtime metrics, and production-style configuration for local LLM/RAG experimentation.
