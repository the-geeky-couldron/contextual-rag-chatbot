# Code Documentation

## High-level structure

The codebase is organized as an application with clear internal modules under `src/contextual_rag/`.

```text
src/contextual_rag/
├── api.py          # FastAPI application factory
├── app.py          # Dependency wiring and health checks
├── cli.py          # CLI entrypoints
├── config.py       # Environment loading and typed settings
├── clients/        # Ollama and Qdrant integrations
├── domain/         # Dataclasses shared across layers
├── ingestion/      # Readers, chunking, contextualization
├── retrieval/      # BM25, hybrid fusion, reranking
├── services/       # Ingestion and chatbot orchestration
└── utils/          # Logging and text helpers
```

## Key modules

### `config.py`

Responsibilities:

- load `.env` and `.env.local`,
- resolve project-relative paths,
- validate numeric and boolean settings,
- expose grouped settings for paths, models, Qdrant, retrieval, generation, and API.

### `clients/ollama.py`

Responsibilities:

- embed text,
- run chat completions,
- parse JSON responses for reranking,
- perform retries with backoff,
- expose a lightweight health check.

### `clients/qdrant_store.py`

Responsibilities:

- create the Qdrant collection if needed,
- upsert chunk vectors,
- search for dense hits,
- delete stale document chunks,
- support local-path and remote-Qdrant modes.

Note: local Qdrant requires UUID-like point ids, so chunk ids are converted into deterministic UUIDs before storage.

### `ingestion/readers.py`

Responsibilities:

- parse markdown,
- parse DOCX,
- OCR standalone and embedded images,
- return normalized `DocumentContent` records.

### `ingestion/contextualizer.py`

Generates a short retrieval-focused contextual prefix for each chunk using the configured generation model.

### `retrieval/bm25.py`

Responsibilities:

- build an in-memory BM25 index,
- search lexical terms over title + context + raw text,
- return neighboring chunks for context expansion.

### `retrieval/hybrid.py`

Responsibilities:

- query dense and sparse retrieval,
- merge them with reciprocal rank fusion,
- give a slight preference to results that appear in both channels,
- optionally pass the candidate set to the reranker.

### `services/ingestion_service.py`

Responsibilities:

- collect supported files,
- read and chunk each document,
- contextualize chunks,
- skip unchanged documents using hashes,
- replace stale chunks for changed documents,
- rebuild the BM25 index after updates.

### `services/chatbot.py`

Responsibilities:

- build a conversation-aware retrieval query,
- retrieve hits,
- expand with neighboring chunks,
- budget the final context window,
- generate a grounded answer,
- return evidence hits alongside the answer.

### `api.py`

Defines the production API surface:

- `GET /healthz`
- `POST /v1/ingest`
- `POST /v1/ask`

## Runtime flow

### Ingestion

1. API or CLI sends one or more paths.
2. `IngestionService` collects supported files.
3. Readers extract text and OCR output.
4. `TokenChunker` builds overlapping chunks.
5. `OllamaContextualizer` creates contextual prefixes.
6. The chunk store removes stale chunks when needed.
7. Qdrant receives fresh embeddings.
8. BM25 rebuilds from the persisted chunk store.

### Retrieval and answering

1. `RAGChatbot` receives a query and optional conversation history.
2. Recent user turns are appended to the retrieval query.
3. Dense retrieval queries Qdrant.
4. Sparse retrieval queries BM25.
5. `HybridRetriever` fuses both rankings.
6. `OllamaReranker` optionally reorders the top candidates.
7. Neighboring chunks are added for local context.
8. `AnswerGenerator` builds the grounded prompt.
9. Ollama returns the answer text.
10. API response includes citations.

## Validation and tests

The repository now includes a `requirements-dev.txt` and a `tests/` directory for smoke-level validation of config and indexing helpers.

## Recommended future extensions

- add async background ingestion,
- add request authentication,
- add retrieval evaluation fixtures,
- add PDF support,
- add metrics and tracing.
