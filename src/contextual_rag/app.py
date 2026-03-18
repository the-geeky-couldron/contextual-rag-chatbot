from __future__ import annotations

from contextual_rag.clients.ollama import OllamaClient
from contextual_rag.clients.qdrant_store import QdrantVectorStore
from contextual_rag.config import AppConfig
from contextual_rag.ingestion.chunker import TokenChunker
from contextual_rag.ingestion.contextualizer import OllamaContextualizer
from contextual_rag.ingestion.readers import DocumentReaderRegistry
from contextual_rag.retrieval.bm25 import BM25Index
from contextual_rag.retrieval.hybrid import HybridRetriever
from contextual_rag.retrieval.reranker import OllamaReranker
from contextual_rag.services.chatbot import AnswerGenerator, RAGChatbot
from contextual_rag.services.chunk_store import JsonlChunkStore
from contextual_rag.services.ingestion_service import IngestionService
from contextual_rag.utils.logging_utils import configure_logging, get_logger


class ApplicationContainer:
    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig.from_env()
        configure_logging(self.config.paths.logs_dir)
        self._logger = get_logger(self.__class__.__name__)
        self._logger.info("Initializing application container")

        self.ollama_client = OllamaClient(self.config.models)
        self.chunk_store = JsonlChunkStore(self.config.paths.chunk_store_path)
        existing_chunks = self.chunk_store.load_all()
        self.bm25_index = BM25Index(existing_chunks)
        self.vector_store = QdrantVectorStore(self.config, self.ollama_client)

        self.reader_registry = DocumentReaderRegistry()
        self.chunker = TokenChunker(
            chunk_size_tokens=self.config.chunking.chunk_size_tokens,
            chunk_overlap_tokens=self.config.chunking.chunk_overlap_tokens,
        )
        self.contextualizer = OllamaContextualizer(
            self.ollama_client,
            self.config.models,
            self.config.chunking,
        )
        self.reranker = OllamaReranker(
            self.ollama_client,
            reranker_model=self.config.models.reranker_model,
        )
        self.retriever = HybridRetriever(
            self.vector_store,
            self.bm25_index,
            self.reranker,
            self.config.retrieval,
        )
        self.answer_generator = AnswerGenerator(
            self.ollama_client,
            self.config.models,
            self.config.generation,
        )
        self.ingestion_service = IngestionService(
            self.reader_registry,
            self.chunker,
            self.contextualizer,
            self.chunk_store,
            self.vector_store,
            self.bm25_index,
        )
        self.chatbot = RAGChatbot(
            self.retriever,
            self.answer_generator,
            self.bm25_index,
            self.config.retrieval,
        )

    def healthcheck(self) -> dict[str, str]:
        self.ollama_client.healthcheck()
        self.vector_store.healthcheck()
        return {
            "status": "ok",
            "generation_model": self.config.models.generation_model,
            "embedding_model": self.config.models.embedding_model,
            "qdrant_collection": self.config.qdrant.collection_name,
        }

    def close(self) -> None:
        self.vector_store.close()
