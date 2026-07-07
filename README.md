# Engineering Knowledge Platform with RAG

Source-grounded technical intelligence for engineering teams.

An end-to-end Retrieval-Augmented Generation (RAG) project that ingests engineering documents, converts them into a searchable corpus, retrieves the most relevant evidence for a question, and generates grounded answers with citations through a working web interface.

## Project Description

Engineering teams often work with fragmented technical notes, incident reviews, maintenance discussions, and support manuals. This project simulates an internal engineering knowledge assistant that helps users query those records through natural language while preserving source traceability.

Instead of answering from a generic language model alone, the system:

- ingests local engineering documents
- chunks them into machine-readable passages
- ranks relevant evidence using a TF-IDF-style retrieval pipeline
- drafts a grounded answer from retrieved passages
- shows citations and supporting evidence in a web UI

The result is a lightweight engineering copilot designed to demonstrate `RAG`, `document ingestion`, `retrieval`, `grounding`, `citation-backed answering`, and `engineering decision support`.

## Short GitHub Description

Use this as your repository description on GitHub:

`RAG-based engineering knowledge platform that retrieves technical evidence from incident notes and manuals, then generates source-grounded answers with citations through a web interface.`

## Why This Project Matters

This project demonstrates:

- `Retrieval-Augmented Generation (RAG)`
- `document ingestion`
- `unstructured data processing`
- `searchable knowledge base`
- `conversational AI`
- `technical question answering`
- `source-grounded response generation`
- `retrieval evaluation`
- `engineering decision support`
- `full-stack integration`

It is especially relevant for AI engineering, applied ML, knowledge systems, aerospace AI, and enterprise AI support workflows.

## Features

- Ingests engineering-style `.txt` documents from a local corpus
- Cleans and chunks raw text into reusable passages
- Builds a pure-Python TF-IDF-style retrieval index
- Retrieves top matching chunks for a user query
- Generates grounded answers with citation metadata
- Exposes backend APIs for health, corpus summary, and question answering
- Supports direct PDF upload, text extraction, and corpus refresh
- Replaces the previous uploaded PDF corpus on each new upload to avoid clutter
- Includes a local frontend for querying and inspecting evidence
- Runs a small evaluation set to measure retrieval hit rate

## Demo Workflow

The application supports this flow:

1. Load source documents such as manuals, incident notes, and maintenance logs
2. Convert them into processed chunks
3. Ask a technical question through the CLI or frontend
4. Retrieve the most relevant document chunks
5. Generate an answer backed by those retrieved passages
6. Review the citations and evidence cards in the UI

## Tech Stack

- `Python`
- `HTML`
- `CSS`
- `JavaScript`
- `http.server` for a lightweight backend
- Custom `TF-IDF-style retrieval` implemented in pure Python

## Project Structure

```text
engineering-knowledge-rag/
  data/
    raw/
      flight_control_manual.txt
      incident_review_notes.txt
      maintenance_discussion_log.txt
    processed/
      chunks.json
  src/
    ingest.py
    rag_pipeline.py
    evaluate.py
    server.py
  static/
    index.html
    styles.css
    app.js
  app.py
  requirements.txt
  README.md
```

## How It Works

### 1. Document Ingestion

Raw engineering documents are stored in `data/raw/`.  
`src/ingest.py`:

- reads each file
- normalizes the text
- splits it into paragraph-aware chunks
- saves the final chunk set to `data/processed/chunks.json`

### 2. Retrieval Pipeline

`src/rag_pipeline.py`:

- tokenizes each chunk
- computes document frequency statistics
- builds TF-IDF-like vectors in pure Python
- compares a user query with each chunk using cosine similarity
- returns the top matching chunks

### 3. Answer Generation

After retrieval, the system:

- selects the best supporting sentences from the retrieved chunks
- composes a grounded answer
- attaches citation metadata including source file, chunk id, and score

### 4. Backend API

`src/server.py` serves both the frontend and the API.

Available endpoints:

- `GET /api/health`
- `GET /api/corpus`
- `POST /api/upload-pdf`
- `POST /api/ask`

### 5. Frontend

The frontend in `static/`:

- shows backend health and corpus stats
- lets users submit questions
- displays the generated answer
- shows citation cards
- exposes the retrieved evidence passages for inspection

## API Reference

### `GET /api/health`

Returns backend status and document count.

Example response:

```json
{
  "status": "ok",
  "documents": 10
}
```

### `GET /api/corpus`

Returns source filenames and chunk count.

Example response:

```json
{
  "sources": [
    "flight_control_manual.txt",
    "incident_review_notes.txt",
    "maintenance_discussion_log.txt"
  ],
  "chunks": 10
}
```

### `POST /api/ask`

Request body:

```json
{
  "question": "What checklist items should analysts use for actuator lag review?",
  "top_k": 3
}
```

### `POST /api/upload-pdf`

Accepts a `multipart/form-data` upload with a single `file` field containing a PDF.

Behavior:

- saves the uploaded PDF locally
- extracts text from the PDF
- writes the extracted text into a temporary uploaded corpus
- rebuilds the chunk index
- refreshes the live RAG backend

Example success response:

```json
{
  "message": "PDF uploaded and indexed successfully.",
  "pdf_file": "control_law_notes.pdf",
  "text_file": "control_law_notes.txt",
  "sources": [
    "control_law_notes.txt",
    "flight_control_manual.txt"
  ],
  "chunks": 16
}
```

Example response:

```json
{
  "question": "What checklist items should analysts use for actuator lag review?",
  "answer": "Based on the retrieved engineering records ...",
  "citations": [
    {
      "chunk_id": "flight_control_manual-4",
      "source": "flight_control_manual.txt",
      "score": 0.1942
    }
  ],
  "retrieved_chunks": [
    {
      "chunk_id": "flight_control_manual-4",
      "source": "flight_control_manual.txt",
      "text": "Section 2. Controller Response Lag ...",
      "score": 0.1942
    }
  ]
}
```

## Setup

### 1. Open the project folder

```bash
cd engineering-knowledge-rag
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Build the processed chunk store

```bash
python app.py ingest
```

### 4. Start the local web app

```bash
python app.py serve --host 127.0.0.1 --port 8012
```

### 5. Open the frontend

Visit:

`http://127.0.0.1:8012/`

You can then upload a text-based PDF directly through the UI and query it immediately.

## CLI Usage

Ask a question directly from the terminal:

```bash
python app.py ask "What conditions indicate that oscillation is turbulence-driven rather than controller-driven?"
```

Run retrieval evaluation:

```bash
python app.py evaluate
```

## Sample Questions

- What conditions indicate that oscillation is turbulence-driven rather than controller-driven?
- Which incident mentions delayed pitch response without turbulence markers?
- What checklist items should analysts use for actuator lag review?
- How should engineers validate repeated actuator lag events?

## Evaluation

This project includes a small retrieval evaluation set in `src/evaluate.py`.

Current verified result:

- `Retrieval hit rate: 3/3 = 100%`

This means the expected source document was retrieved for each evaluation query in the sample benchmark.

## Resume / Portfolio Value

You can describe this project as:

- Built a `RAG-based engineering knowledge platform` that ingests technical notes, incident reviews, and support manuals into a searchable corpus for source-grounded question answering.
- Implemented a `pure-Python retrieval pipeline` using chunking, TF-IDF-style ranking, cosine similarity, and citation-backed answer generation.
- Developed a `frontend + backend workflow` that exposes answer generation, citation inspection, and evidence review through a local web interface.

## Future Improvements

- Replace TF-IDF retrieval with embedding-based semantic search
- Add PDF parsing and richer ingestion pipelines
- Support document upload through the UI
- Add chat history and multi-turn context
- Add reranking for better retrieval precision
- Deploy with FastAPI and a production frontend stack
- Integrate vector databases such as FAISS, Chroma, or Weaviate

## License

This project is currently for portfolio and educational use.
