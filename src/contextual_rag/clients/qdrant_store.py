from __future__ import annotations

import importlib
from collections.abc import Sequence

from contextual_rag.clients.ollama import OllamaClient
from contextual_rag.config import AppConfig
from contextual_rag.domain.models import ChunkRecord, SearchHit
from contextual_rag.utils.logging_utils import get_logger
from contextual_rag.utils.text import stable_uuid

qdrant_client_module = importlib.import_module("qdrant_client")
qdrant_models = importlib.import_module("qdrant_client.http.models")
QdrantClient = qdrant_client_module.QdrantClient
Distance = qdrant_models.Distance
FieldCondition = qdrant_models.FieldCondition
Filter = qdrant_models.Filter
FilterSelector = qdrant_models.FilterSelector
MatchAny = qdrant_models.MatchAny
PointStruct = qdrant_models.PointStruct
VectorParams = qdrant_models.VectorParams


class QdrantVectorStore:
    def __init__(self, config: AppConfig, ollama_client: OllamaClient) -> None:
        self._config = config
        self._ollama_client = ollama_client
        self._logger = get_logger(self.__class__.__name__)
        self._collection_name = config.qdrant.collection_name
        if config.qdrant.url:
            self._client = QdrantClient(
                url=config.qdrant.url,
                api_key=config.qdrant.api_key,
                prefer_grpc=config.qdrant.prefer_grpc,
            )
        else:
            self._client = QdrantClient(path=str(config.paths.qdrant_dir))
        self._vector_size: int | None = None

    def upsert(self, chunks: Sequence[ChunkRecord]) -> None:
        if not chunks:
            self._logger.info("No chunks received for vector upsert")
            return

        chunk_list = list(chunks)
        embeddings = self._ollama_client.embed([chunk.contextualized_text for chunk in chunk_list])
        if len(chunk_list) != len(embeddings):
            raise RuntimeError("Embedding count did not match chunk count.")
        self._ensure_collection(len(embeddings[0]))

        points = [
            PointStruct(
                id=stable_uuid(chunk.chunk_id),
                vector=embeddings[index],
                payload={
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "document_hash": chunk.document_hash,
                    "source_path": chunk.source_path,
                    "title": chunk.title,
                    "chunk_index": chunk.chunk_index,
                    "raw_text": chunk.raw_text,
                    "context_text": chunk.context_text,
                    "contextualized_text": chunk.contextualized_text,
                },
            )
            for index, chunk in enumerate(chunk_list)
        ]
        self._client.upsert(collection_name=self._collection_name, points=points)
        self._logger.info("Upserted %s chunk(s) into Qdrant", len(points))

    def search(self, query: str, limit: int) -> list[SearchHit]:
        if limit <= 0:
            return []
        if not self._client.collection_exists(self._collection_name):
            self._logger.info("Qdrant collection %s does not exist yet", self._collection_name)
            return []
        query_vector = self._ollama_client.embed([query])[0]
        self._ensure_collection(len(query_vector))
        response = self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        hits: list[SearchHit] = []
        for point in response.points:
            payload = dict(point.payload or {})
            chunk = ChunkRecord.from_dict(payload)
            hits.append(SearchHit(chunk=chunk, score=float(point.score), channel="dense"))
        self._logger.info("Dense search returned %s hit(s)", len(hits))
        return hits

    def delete_documents(self, document_ids: Sequence[str]) -> int:
        if not document_ids:
            return 0
        if not self._client.collection_exists(self._collection_name):
            return 0

        unique_document_ids = sorted(set(document_ids))
        selector = FilterSelector(
            filter=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchAny(any=unique_document_ids),
                    )
                ]
            )
        )
        self._client.delete(collection_name=self._collection_name, points_selector=selector)
        self._logger.info(
            "Deleted Qdrant points for %s document(s)",
            len(unique_document_ids),
        )
        return len(unique_document_ids)

    def healthcheck(self) -> bool:
        self._client.get_collections()
        return True

    def close(self) -> None:
        close_method = getattr(self._client, "close", None)
        if callable(close_method):
            close_method()

    def _ensure_collection(self, vector_size: int) -> None:
        if (
            self._vector_size == vector_size
            and self._client.collection_exists(self._collection_name)
        ):
            return
        if not self._client.collection_exists(self._collection_name):
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            self._logger.info(
                "Created Qdrant collection %s with vector size %s",
                self._collection_name,
                vector_size,
            )
        self._vector_size = vector_size
