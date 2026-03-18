# Hybrid Contextual RAG Chatbot

This repository is now set up as an application-first codebase for a production-style hybrid/contextual RAG chatbot, not as an installable Python package workflow.

It combines:

- contextual chunk enrichment,
- dense retrieval with Ollama embeddings,
- BM25 sparse retrieval on source-aware text,
- reciprocal rank fusion,
- optional LLM reranking,
- neighboring chunk expansion for richer context,
- conversation-aware retrieval for follow-up questions,
- grounded answer generation with citations,
- local or remote Qdrant support,
- OCR for markdown-linked and DOCX-embedded images,
- a FastAPI service for production deployment.

## Default model stack

- Generation model: `gemma3-rag:12b`
- Base Ollama model: `gemma3:12b`
- Reranker model: `gemma3:12b`
- Embedding model: `nomic-embed-text`

Why `gemma3:12b`?

- It is a better default than the earlier Gemma-family setup for this repo.
- It has a large `128K` context window in Ollama, which helps contextual chunking and grounded answer synthesis.
- It is strong enough for local RAG answer generation without jumping straight to a much heavier 27B deployment.

If your machine is resource-constrained, the practical fallback is `gemma3:4b`, but the default in this codebase is `12b` as requested.

## What changed

- Added a FastAPI service with `/healthz`, `/v1/ingest`, and `/v1/ask`.
- Added `.env` and `.env.example` so the app can run without hidden config.
- Switched the repository to explicit runtime dependencies in `requirements.txt`.
- Added Docker support for containerized deployment.
- Improved ingestion so changed documents replace stale chunks instead of accumulating duplicates.
- Added remote Qdrant configuration support.
- Added conversation-aware retrieval and neighboring chunk expansion.
- Added retry/backoff and health checks for Ollama.
- Updated defaults to `gemma3:12b`-based generation.

## Architecture

```text
Documents (.md / .docx / images)
        |
        v
Document readers -> OCR -> chunking -> contextual chunk generation
        |
        +--> JSONL chunk store
        +--> Qdrant vector index
        +--> BM25 sparse index
                        |
                        v
      dense + sparse retrieval -> RRF fusion -> reranking -> chunk expansion
                                               |
                                               v
                              grounded answer generation with citations
```

## Quick start

1. Create the environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Review `.env` and adjust paths or model tags if needed.

3. Pull and create the Ollama models.

```bash
python scripts/setup_ollama.py
```

4. Ingest documents.

```bash
python main.py ingest ./docs
```

5. Start the API.

```bash
python main.py serve
```

6. Ask a question.

```bash
curl http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the key troubleshooting steps?",
    "conversation_history": []
  }'
```

## CLI usage

Launch the graphical web UI (Streamlit):

```bash
python main.py ui
```

Single question:

```bash
python main.py ask "What are the key troubleshooting steps?"
```

Interactive chat:

```bash
python main.py chat
```

Run the API server:

```bash
python main.py serve --host 0.0.0.0 --port 8000
```

Alternative production server command:

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

## API endpoints

- `GET /healthz` - checks Ollama and Qdrant connectivity
- `POST /v1/ingest` - ingests one or more files or directories
- `POST /v1/ask` - runs hybrid/contextual retrieval and returns answer + citations

Example ingest request:

```bash
curl http://localhost:8000/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths": ["./docs"]}'
```

## Supported documents

- `.md`
- `.docx`
- `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, `.gif`, `.webp`

## Configuration

The app auto-loads `.env` and `.env.local`.

Important variables:

- `APP_HOST`, `APP_PORT`
- `OLLAMA_BASE_URL`
- `OLLAMA_GENERATION_MODEL`
- `OLLAMA_EMBEDDING_MODEL`
- `OLLAMA_RERANKER_MODEL`
- `OLLAMA_TIMEOUT_SECONDS`
- `OLLAMA_MAX_RETRIES`
- `OLLAMA_RETRY_BACKOFF_SECONDS`
- `RAG_DATA_DIR`, `RAG_LOG_DIR`, `RAG_QDRANT_DIR`, `RAG_CHUNK_STORE`
- `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION_NAME`, `QDRANT_PREFER_GRPC`
- `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_CONTEXTUAL_DOCUMENT_CHAR_LIMIT`
- `RAG_DENSE_TOP_K`, `RAG_SPARSE_TOP_K`, `RAG_RRF_CONSTANT`
- `RAG_RERANK_CANDIDATES`, `RAG_FINAL_TOP_K`, `RAG_ENABLE_RERANKING`
- `RAG_CONTEXT_WINDOW`, `RAG_QUERY_HISTORY_TURNS`
- `RAG_ANSWER_CONTEXT_CHUNKS`, `RAG_ANSWER_CONTEXT_CHARACTERS`
- `RAG_ANSWER_TEMPERATURE`, `RAG_CONVERSATION_TURNS`

## Docker

Build:

```bash
docker build -t hybrid-contextual-rag .
```

Run:

```bash
docker run --rm -p 8000:8000 --env-file .env hybrid-contextual-rag
```

Note: if Ollama runs outside the container, point `OLLAMA_BASE_URL` at a reachable host.

## Validation

Development tooling:

```bash
pip install -r requirements-dev.txt
pytest
```

## Project layout

```text
.
├── .env
├── Dockerfile
├── README.md
├── main.py
├── server.py
├── requirements.txt
├── requirements-dev.txt
├── scripts/
├── src/contextual_rag/
├── docs/
└── data/
```

## Notes

- Qdrant can run locally on disk or remotely through `QDRANT_URL`.
- Re-ingesting a changed document replaces stale chunks instead of leaving duplicates behind.
- The interactive chat now uses prior turns to improve retrieval for follow-up questions.
- Logs are written to `logs/app.log`.

## License

MIT
