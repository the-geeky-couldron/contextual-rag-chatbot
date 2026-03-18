# Setup Guide

This guide walks through setting up the Hybrid Contextual RAG Chatbot from a fresh environment through to running the service.

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/) installed and running
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on your system
- At least 16GB RAM for the 12B model (8GB minimum for 4B fallback)

## 1. Clone and Set Up the Virtual Environment

```bash
# Navigate to your project directory
cd /path/to/rag-chatbot

# Create and activate virtual environment
python3.11 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 2. Configure Environment Variables

The project includes a `.env` file with defaults. Review and adjust as needed:

```bash
# Copy the example file
cp .env.example .env

# Edit .env with your preferred settings
nano .env
```

Key variables to review:

| Variable | Description | Default |
|----------|-------------|---------|
| `OLLAMA_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `OLLAMA_GENERATION_MODEL` | Model for answer generation | `gemma3-rag:12b` |
| `OLLAMA_EMBEDDING_MODEL` | Model for embeddings | `nomic-embed-text` |
| `OLLAMA_RERANKER_MODEL` | Model for reranking | `gemma3:12b` |
| `APP_PORT` | API server port | `8000` |
| `RAG_DATA_DIR` | Data storage directory | `./data` |

### Resource-Constrained Machines

If you have limited RAM, switch to smaller models in `.env`:

```bash
OLLAMA_GENERATION_MODEL=gemma3-rag:4b
OLLAMA_RERANKER_MODEL=gemma3:4b
```

## 3. Set Up Ollama Models

Pull and configure the required Ollama models:

```bash
# Run the setup script (downloads ~10GB for 12B models)
python scripts/setup_ollama.py
```

This script:
- Pulls the base model (`gemma3:12b` by default)
- Pulls the embedding model (`nomic-embed-text`)
- Pulls the reranker model (`gemma3:12b`)
- Creates a custom RAG-aware model (`gemma3-rag:12b`)
- Validates that all models are working

### Manual Model Setup (Optional)

If you prefer manual setup:

```bash
# Pull models
ollama pull gemma3:12b
ollama pull nomic-embed-text

# Create the RAG-tuned model
cat > ollama/Modelfile << 'EOF'
FROM gemma3:12b
PARAMETER num_ctx 8192
PARAMETER temperature 0.1
SYSTEM You are a retrieval-augmented assistant used in a hybrid contextual RAG pipeline. Always prioritize retrieved evidence, avoid hallucinations, and explicitly say when the answer is not grounded in the supplied context. When sources are available, cite them.
EOF

ollama create gemma3-rag:12b -f ollama/Modelfile
```

## 4. Verify System Dependencies

Ensure Tesseract is installed and accessible:

```bash
# Check Tesseract installation
tesseract --version

# If not installed (macOS)
brew install tesseract

# If not installed (Ubuntu/Debian)
sudo apt-get install tesseract-ocr
```

## 5. Ingest Documents

Add your documents to the `docs/` directory (or any path you prefer):

```bash
# Ingest a directory
python main.py ingest ./docs

# Or ingest specific files
python main.py ingest ./docs/readme.md ./docs/specs.md
```

Supported formats:
- Markdown (`.md`)
- Word documents (`.docx`)
- Images with OCR (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, `.gif`, `.webp`)

## 6. Run the Service

### Option A: Web UI (Streamlit)

The easiest way to interact with the RAG chatbot:

```bash
python main.py ui
```
This will open a browser window at `http://localhost:8501` with a graphical chat interface, complete with expandable source citations and conversation history.

### Option B: CLI Interface

```bash
# Ask a single question
python main.py ask "What are the deployment steps?"

# Start interactive chat
python main.py chat
```

### Option B: API Server

```bash
# Start the server
python main.py serve

# Or use uvicorn directly
uvicorn server:app --host 0.0.0.0 --port 8000
```

### Option C: Docker

```bash
# Build the image
docker build -t hybrid-contextual-rag .

# Run the container
docker run --rm -p 8000:8000 --env-file .env hybrid-contextual-rag
```

Note: If Ollama runs outside the container, set `OLLAMA_BASE_URL` to your host's IP address.

## 7. Use the API

### Health Check

```bash
curl http://localhost:8000/healthz
```

### Ingest Documents via API

```bash
curl -X POST http://localhost:8000/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths": ["./docs"]}'
```

### Ask a Question

```bash
curl -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the key troubleshooting steps?",
    "conversation_history": []
  }'
```

### Follow-up Question (with Conversation History)

```bash
curl -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How do I fix that error?",
    "conversation_history": [
      {"role": "user", "content": "What are the key troubleshooting steps?"},
      {"role": "assistant", "content": "First check the logs at logs/app.log..."}
    ]
  }'
```

## 8. Development Workflow

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest

# Run linter
ruff check .

# Run linter with auto-fix
ruff check --fix .
```

## Troubleshooting

### Ollama Connection Errors

- Ensure Ollama is running: `ollama list`
- Check the URL in `.env` matches your Ollama host
- For Docker setups, use your host's LAN IP instead of `localhost`

### Out of Memory Errors

- Switch to smaller models in `.env`
- Reduce `RAG_DENSE_TOP_K` and `RAG_SPARSE_TOP_K`
- Reduce `RAG_ANSWER_CONTEXT_CHUNKS`

### Empty Retrieval Results

- Verify documents were ingested: check `data/chunks.jsonl`
- Check logs: `tail -f logs/app.log`
- Try broader queries to confirm retrieval is working

### Tesseract Not Found

- Add Tesseract to your system PATH
- Or install: `brew install tesseract` (macOS) / `sudo apt-get install tesseract-ocr` (Linux)

## Project Structure

```
.
├── .env                  # Runtime configuration (create from .env.example)
├── .env.example          # Configuration template
├── Dockerfile            # Container definition
├── main.py               # CLI entrypoint
├── server.py             # Production API entrypoint
├── requirements.txt      # Runtime dependencies
├── requirements-dev.txt  # Development dependencies
├── scripts/
│   └── setup_ollama.py  # Model setup script
├── src/contextual_rag/
│   ├── api.py           # FastAPI application
│   ├── app.py           # Dependency injection container
│   ├── cli.py           # CLI commands
│   ├── config.py        # Configuration management
│   ├── clients/         # Ollama and Qdrant clients
│   ├── domain/          # Data models
│   ├── ingestion/       # Document processing
│   ├── retrieval/       # Hybrid retrieval
│   └── services/        # Business logic
├── docs/                # Documentation
└── data/                # Chunk store and vector DB (created at runtime)
```

## Next Steps

- Add more documents to `docs/` and re-ingest
- Explore configuration options in `.env`
- Integrate with existing systems via the API
- Set up monitoring and logging as needed for production
