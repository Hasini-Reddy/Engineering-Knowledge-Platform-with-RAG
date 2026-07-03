# Engineering Knowledge Platform with RAG

A lightweight engineering knowledge platform that ingests technical documents, chunks them into a searchable corpus, retrieves relevant context, and drafts source-grounded answers with citations.

## Why this project matters

This project demonstrates:

- `Retrieval-Augmented Generation (RAG)`
- `document ingestion`
- `unstructured data processing`
- `searchable knowledge base`
- `conversational AI`
- `engineering decision support`
- `source-grounded response generation`
- `retrieval evaluation`

It is designed to mirror the workflow of teams that need to turn historical engineering notes, incident summaries, and maintenance manuals into a reusable AI knowledge system.

## Features

- Ingests `.txt` engineering documents from a local corpus
- Cleans and chunks raw text into machine-readable passages
- Builds a TF-IDF retrieval index for fast question answering
- Retrieves top matching chunks with source metadata
- Generates grounded draft answers with citations
- Runs a small evaluation set to measure retrieval hit rate

## Project Structure

```text
engineering-knowledge-rag/
  data/
    raw/
    processed/
  src/
    ingest.py
    rag_pipeline.py
    evaluate.py
  app.py
  requirements.txt
```

## Quick Start

```bash
python -m pip install -r requirements.txt
python app.py ingest
python app.py ask "What actions are recommended when repeated pitch oscillation appears after turbulence?"
python app.py evaluate
python app.py serve
```

Then open `http://127.0.0.1:8000` in your browser to use the frontend.

## Sample Questions

- What conditions indicate that oscillation is turbulence-driven rather than controller-driven?
- How should engineers validate repeated actuator lag events?
- Which maintenance records mention delayed pitch response after command input?

## Resume-Ready Impact

- Built a `RAG` pipeline that transformed engineering notes and incident summaries into a searchable knowledge base for source-grounded question answering.
- Improved engineering knowledge retrieval by implementing document chunking, TF-IDF ranking, citation-backed responses, and evaluation workflows.
- Simulated an internal AI copilot for technical teams by drafting concise answers from historical documents while preserving source traceability.
