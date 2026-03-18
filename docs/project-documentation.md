# Project Documentation

## Overview

This application implements a hybrid/contextual RAG chatbot designed for local-first deployment with Ollama and Qdrant.

The current flow is:

1. read and normalize source documents,
2. run OCR where needed,
3. split content into overlapping chunks,
4. generate chunk-level contextual summaries,
5. index chunks in both dense and sparse retrieval systems,
6. fuse dense and sparse results,
7. optionally rerank the candidate set,
8. expand context with neighboring chunks,
9. generate a grounded answer with citations.

## Runtime profile

- App server: FastAPI + Uvicorn
- Generation model: `gemma3-rag:12b`
- Base Ollama model: `gemma3:12b`
- Reranker model: `gemma3:12b`
- Embedding model: `nomic-embed-text`
- Vector store: Qdrant local mode or remote Qdrant
- Sparse retrieval: in-memory BM25
- OCR: Tesseract via `pytesseract`

## Why `gemma3:12b`

`gemma3:12b` is the default because it gives a better balance of answer quality, grounding behavior, and practical local deployment than the smaller earlier configuration. Its 128K context window is especially useful for contextual chunk generation and evidence synthesis.

## Application entrypoints

- `python main.py ingest ...`
- `python main.py ask ...`
- `python main.py chat`
- `python main.py serve`
- `uvicorn server:app --host 0.0.0.0 --port 8000`

## Data stores

### JSONL chunk store

`data/chunks.jsonl` is the app-side source of truth for persisted chunk metadata.

Each chunk stores:

- document id,
- document hash,
- source path,
- title,
- chunk index,
- raw chunk text,
- contextual prefix,
- contextualized text.

### Qdrant

Qdrant stores dense vectors for contextualized chunks. The app supports:

- local embedded storage through `RAG_QDRANT_DIR`, or
- remote Qdrant through `QDRANT_URL` and `QDRANT_API_KEY`.

## Ingestion pipeline

### File collection

The ingestion service recursively walks the provided files and directories, collecting only supported document types.

### Readers

- Markdown reader
  - strips most markdown syntax,
  - resolves local image references,
  - OCRs local markdown-linked images.
- DOCX reader
  - extracts paragraphs and tables,
  - scans `word/media/*`,
  - OCRs embedded images.
- Image reader
  - treats the image as OCR-first content.

### Chunking

The chunker splits normalized text into overlapping token windows.

Defaults:

- chunk size: `220`
- overlap: `40`

### Contextualization

For each chunk, the contextualizer sends:

- the document title,
- a bounded document view,
- the raw chunk,
- an instruction to return a short retrieval-oriented context string.

The result is prepended to the chunk before indexing.

### Incremental update behavior

Each document is hashed after normalization.

- unchanged documents are skipped,
- changed documents replace their previous chunks,
- empty documents remove previous chunks if they existed.

This prevents stale duplicate chunks from accumulating during repeated ingestion.

## Retrieval pipeline

### Dense retrieval

- embeds the query with Ollama,
- searches Qdrant for nearest contextualized chunks.

### Sparse retrieval

- tokenizes the query,
- runs BM25 against title + context text + raw text.

### Fusion

Dense and sparse results are merged with reciprocal rank fusion.

Chunks returned by both channels receive a small consensus boost so documents that match semantically and lexically are favored.

### Reranking

If enabled, the fused candidate pool is reranked with an Ollama JSON-only prompt.

### Context expansion

After ranking, the chatbot adds neighboring chunks from the same source document. This helps preserve local context around highly relevant segments.

### Conversation-aware retrieval

Recent user turns are folded into the retrieval query so follow-up questions like “what about the previous step?” remain grounded.

## Answer generation

The answer generator:

- caps context by chunk count,
- caps context by character budget,
- includes recent conversation turns,
- instructs the model to stay grounded,
- asks for a concise answer followed by sources.

If no evidence is found, the app returns a clear no-evidence response instead of forcing generation.

## API contract

### `GET /healthz`

Returns service health and active model/index settings.

### `POST /v1/ingest`

Request:

```json
{
  "paths": ["./docs"]
}
```

Response:

```json
{
  "ingested_chunks": 42
}
```

### `POST /v1/ask`

Request:

```json
{
  "query": "What are the deployment steps?",
  "conversation_history": [
    {"role": "user", "content": "Tell me about deployment."}
  ]
}
```

Response:

```json
{
  "answer": "...",
  "citations": [
    {
      "source_path": "...",
      "title": "...",
      "chunk_index": 3,
      "score": 0.91,
      "channel": "hybrid"
    }
  ]
}
```

## Configuration files

- `.env` - local runtime defaults included in the repo
- `.env.example` - template for deployment environments

The config loader also supports `.env.local` overrides.

## Deployment notes

- Install Tesseract on the host or in the container.
- Ensure Ollama is running and the configured models are pulled.
- Use remote Qdrant for multi-host or persistent deployment.
- Keep `data/` and `logs/` on persistent storage if running in containers.

## Operational gaps still worth adding later

- request authentication,
- structured metrics/tracing,
- async ingestion for large document sets,
- evaluation datasets for retrieval quality,
- PDF ingestion if your documents require it.
