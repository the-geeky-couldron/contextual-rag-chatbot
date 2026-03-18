from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_env_file(path: Path, *, protected_keys: set[str], override: bool = False) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        cleaned_key = key.strip()
        cleaned_value = value.strip().strip('"').strip("'")
        if cleaned_key:
            if cleaned_key in protected_keys:
                continue
            if override or cleaned_key not in os.environ:
                os.environ[cleaned_key] = cleaned_value


def _resolve_root_dir() -> Path:
    configured_root = os.getenv("RAG_APP_ROOT")
    if configured_root:
        return Path(configured_root).expanduser().resolve()

    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "main.py").exists() or (candidate / "src" / "contextual_rag").exists():
            return candidate
    return Path(__file__).resolve().parents[2]


def _resolve_path(value: str | None, default: Path, root_dir: Path) -> Path:
    if value is None:
        return default.resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root_dir / path
    return path.resolve()


def _read_int(name: str, default: int, *, minimum: int | None = None) -> int:
    value = int(os.getenv(name, str(default)))
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _read_float(name: str, default: float, *, minimum: float | None = None) -> float:
    value = float(os.getenv(name, str(default)))
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _read_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default).lower()).lower() in {"1", "true", "yes", "on"}


@dataclass
class PathSettings:
    root_dir: Path
    data_dir: Path
    logs_dir: Path
    qdrant_dir: Path
    chunk_store_path: Path


@dataclass
class ModelSettings:
    ollama_base_url: str = "http://localhost:11434"
    generation_model: str = "gemma3-rag:12b"
    embedding_model: str = "nomic-embed-text"
    reranker_model: str | None = "gemma3:12b"
    request_timeout_seconds: int = 180
    max_retries: int = 3
    retry_backoff_seconds: float = 1.5


@dataclass
class QdrantSettings:
    collection_name: str = "contextual_chunks"
    url: str | None = None
    api_key: str | None = None
    prefer_grpc: bool = False


@dataclass
class ChunkingSettings:
    chunk_size_tokens: int = 220
    chunk_overlap_tokens: int = 40
    contextual_document_char_limit: int = 18_000


@dataclass
class RetrievalSettings:
    dense_top_k: int = 30
    sparse_top_k: int = 30
    rrf_constant: int = 60
    rerank_candidate_count: int = 20
    final_top_k: int = 8
    reranking_enabled: bool = True
    context_window: int = 1
    query_history_turns: int = 3


@dataclass
class GenerationSettings:
    answer_max_context_chunks: int = 12
    answer_max_context_characters: int = 14_000
    answer_temperature: float = 0.1
    conversation_turn_window: int = 6


@dataclass
class ApiSettings:
    host: str = "0.0.0.0"
    port: int = 8000


@dataclass
class AppConfig:
    paths: PathSettings
    models: ModelSettings
    qdrant: QdrantSettings
    chunking: ChunkingSettings
    retrieval: RetrievalSettings
    generation: GenerationSettings
    api: ApiSettings

    @classmethod
    def from_env(cls) -> AppConfig:
        root_dir = _resolve_root_dir()
        protected_keys = set(os.environ)
        _load_env_file(root_dir / ".env", protected_keys=protected_keys)
        _load_env_file(root_dir / ".env.local", protected_keys=protected_keys, override=True)

        data_dir = _resolve_path(os.getenv("RAG_DATA_DIR"), root_dir / "data", root_dir)
        logs_dir = _resolve_path(os.getenv("RAG_LOG_DIR"), root_dir / "logs", root_dir)
        qdrant_dir = _resolve_path(os.getenv("RAG_QDRANT_DIR"), data_dir / "qdrant", root_dir)
        chunk_store_path = _resolve_path(
            os.getenv("RAG_CHUNK_STORE"),
            data_dir / "chunks.jsonl",
            root_dir,
        )

        data_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        if not os.getenv("QDRANT_URL"):
            qdrant_dir.mkdir(parents=True, exist_ok=True)

        return cls(
            paths=PathSettings(
                root_dir=root_dir,
                data_dir=data_dir,
                logs_dir=logs_dir,
                qdrant_dir=qdrant_dir,
                chunk_store_path=chunk_store_path,
            ),
            models=ModelSettings(
                ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                generation_model=os.getenv("OLLAMA_GENERATION_MODEL", "gemma3-rag:12b"),
                embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
                reranker_model=os.getenv("OLLAMA_RERANKER_MODEL", "gemma3:12b") or None,
                request_timeout_seconds=_read_int("OLLAMA_TIMEOUT_SECONDS", 180, minimum=1),
                max_retries=_read_int("OLLAMA_MAX_RETRIES", 3, minimum=1),
                retry_backoff_seconds=_read_float(
                    "OLLAMA_RETRY_BACKOFF_SECONDS",
                    1.5,
                    minimum=0.1,
                ),
            ),
            qdrant=QdrantSettings(
                collection_name=os.getenv("QDRANT_COLLECTION_NAME", "contextual_chunks"),
                url=os.getenv("QDRANT_URL") or None,
                api_key=os.getenv("QDRANT_API_KEY") or None,
                prefer_grpc=_read_bool("QDRANT_PREFER_GRPC", False),
            ),
            chunking=ChunkingSettings(
                chunk_size_tokens=_read_int("RAG_CHUNK_SIZE", 220, minimum=50),
                chunk_overlap_tokens=_read_int("RAG_CHUNK_OVERLAP", 40, minimum=0),
                contextual_document_char_limit=_read_int(
                    "RAG_CONTEXTUAL_DOCUMENT_CHAR_LIMIT",
                    18_000,
                    minimum=500,
                ),
            ),
            retrieval=RetrievalSettings(
                dense_top_k=_read_int("RAG_DENSE_TOP_K", 30, minimum=1),
                sparse_top_k=_read_int("RAG_SPARSE_TOP_K", 30, minimum=1),
                rrf_constant=_read_int("RAG_RRF_CONSTANT", 60, minimum=1),
                rerank_candidate_count=_read_int("RAG_RERANK_CANDIDATES", 20, minimum=1),
                final_top_k=_read_int("RAG_FINAL_TOP_K", 8, minimum=1),
                reranking_enabled=_read_bool("RAG_ENABLE_RERANKING", True),
                context_window=_read_int("RAG_CONTEXT_WINDOW", 1, minimum=0),
                query_history_turns=_read_int("RAG_QUERY_HISTORY_TURNS", 3, minimum=0),
            ),
            generation=GenerationSettings(
                answer_max_context_chunks=_read_int("RAG_ANSWER_CONTEXT_CHUNKS", 12, minimum=1),
                answer_max_context_characters=_read_int(
                    "RAG_ANSWER_CONTEXT_CHARACTERS",
                    14_000,
                    minimum=1_000,
                ),
                answer_temperature=_read_float("RAG_ANSWER_TEMPERATURE", 0.1, minimum=0.0),
                conversation_turn_window=_read_int("RAG_CONVERSATION_TURNS", 6, minimum=0),
            ),
            api=ApiSettings(
                host=os.getenv("APP_HOST", "0.0.0.0"),
                port=_read_int("APP_PORT", 8000, minimum=1),
            ),
        )
