from __future__ import annotations

from pathlib import Path

from contextual_rag.clients.qdrant_store import QdrantVectorStore
from contextual_rag.domain.models import ChunkRecord
from contextual_rag.ingestion.chunker import TokenChunker
from contextual_rag.ingestion.contextualizer import OllamaContextualizer
from contextual_rag.ingestion.readers import DocumentReaderRegistry
from contextual_rag.retrieval.bm25 import BM25Index
from contextual_rag.services.chunk_store import JsonlChunkStore
from contextual_rag.utils.logging_utils import get_logger
from contextual_rag.utils.text import normalize_whitespace, sha1_text


class IngestionService:
    def __init__(
        self,
        reader_registry: DocumentReaderRegistry,
        chunker: TokenChunker,
        contextualizer: OllamaContextualizer,
        chunk_store: JsonlChunkStore,
        vector_store: QdrantVectorStore,
        bm25_index: BM25Index,
    ) -> None:
        self._reader_registry = reader_registry
        self._chunker = chunker
        self._contextualizer = contextualizer
        self._chunk_store = chunk_store
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._logger = get_logger(self.__class__.__name__)

    def ingest_paths(self, raw_paths: list[str]) -> int:
        files = self._collect_supported_files(raw_paths)
        self._logger.info("Starting ingestion for %s file(s)", len(files))
        ingested_chunks: list[ChunkRecord] = []
        stale_document_ids: list[str] = []
        for file_path in files:
            file_chunks, stale_document_id = self._ingest_file(file_path)
            ingested_chunks.extend(file_chunks)
            if stale_document_id:
                stale_document_ids.append(stale_document_id)

        if stale_document_ids:
            self._chunk_store.delete_document_chunks(stale_document_ids)
            self._vector_store.delete_documents(stale_document_ids)

        if ingested_chunks:
            self._chunk_store.save_many(ingested_chunks)
            self._vector_store.upsert(ingested_chunks)
            all_chunks = self._chunk_store.load_all()
            self._bm25_index.rebuild(all_chunks)
        elif stale_document_ids:
            self._bm25_index.rebuild(self._chunk_store.load_all())
        self._logger.info("Completed ingestion with %s chunk(s)", len(ingested_chunks))
        return len(ingested_chunks)

    def _collect_supported_files(self, raw_paths: list[str]) -> list[Path]:
        files: list[Path] = []
        for raw_path in raw_paths:
            path = Path(raw_path).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(f"Path does not exist: {path}")
            if path.is_file() and self._reader_registry.supports(path):
                files.append(path)
                continue
            if path.is_dir():
                for candidate in sorted(path.rglob("*")):
                    if candidate.is_file() and self._reader_registry.supports(candidate):
                        files.append(candidate)
        unique_files = sorted(set(files))
        self._logger.info("Collected %s supported file(s)", len(unique_files))
        return unique_files

    def _ingest_file(self, path: Path) -> tuple[list[ChunkRecord], str | None]:
        document = self._reader_registry.read(path)
        combined_text = normalize_whitespace(f"{document.text} {document.extracted_image_text}")
        existing_document_hash = self._chunk_store.document_hash(document.document_id)
        if not combined_text:
            self._logger.warning("Skipping empty document %s", path)
            return [], document.document_id if existing_document_hash else None

        document_hash = sha1_text(combined_text)
        if existing_document_hash == document_hash:
            self._logger.info("Skipping unchanged document %s", path)
            return [], None

        chunks = self._chunker.split(combined_text)
        records: list[ChunkRecord] = []
        for chunk_index, chunk_text in enumerate(chunks):
            context_text = self._contextualizer.contextualize(
                combined_text,
                chunk_text,
                document.title,
            )
            contextualized_text = normalize_whitespace(f"{context_text}\n\n{chunk_text}")
            chunk_id = sha1_text(f"{document.document_id}:{chunk_index}:{chunk_text}")
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    document_hash=document_hash,
                    source_path=document.source_path,
                    title=document.title,
                    chunk_index=chunk_index,
                    raw_text=chunk_text,
                    context_text=context_text,
                    contextualized_text=contextualized_text,
                )
            )
        self._logger.info("Built %s contextualized chunk(s) for %s", len(records), path)
        return records, document.document_id
