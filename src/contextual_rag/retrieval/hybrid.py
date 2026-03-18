from __future__ import annotations

from contextual_rag.config import RetrievalSettings
from contextual_rag.domain.models import SearchHit
from contextual_rag.retrieval.bm25 import BM25Index
from contextual_rag.retrieval.reranker import OllamaReranker
from contextual_rag.utils.logging_utils import get_logger


class HybridRetriever:
    def __init__(
        self,
        dense_retriever,
        bm25_index: BM25Index,
        reranker: OllamaReranker,
        settings: RetrievalSettings,
    ) -> None:
        self._dense_retriever = dense_retriever
        self._bm25_index = bm25_index
        self._reranker = reranker
        self._settings = settings
        self._logger = get_logger(self.__class__.__name__)

    def retrieve(self, query: str) -> list[SearchHit]:
        dense_hits = self._dense_retriever.search(query, self._settings.dense_top_k)
        sparse_hits = self._bm25_index.search(query, self._settings.sparse_top_k)
        fused_hits = self._reciprocal_rank_fusion(dense_hits, sparse_hits)
        self._logger.info("Fused retrieval produced %s candidate chunk(s)", len(fused_hits))

        if self._settings.reranking_enabled:
            rerank_pool = fused_hits[: self._settings.rerank_candidate_count]
            reranked = self._reranker.rerank(query, rerank_pool, self._settings.final_top_k)
            self._logger.info("Reranked results down to %s chunk(s)", len(reranked))
            return reranked

        return fused_hits[: self._settings.final_top_k]

    def _reciprocal_rank_fusion(self, *ranked_lists: list[SearchHit]) -> list[SearchHit]:
        scores: dict[str, float] = {}
        hits_by_id: dict[str, SearchHit] = {}
        channel_counts: dict[str, int] = {}

        for ranked_list in ranked_lists:
            for rank, hit in enumerate(ranked_list, start=1):
                chunk_id = hit.chunk.chunk_id
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (
                    self._settings.rrf_constant + rank
                )
                hits_by_id.setdefault(chunk_id, hit)
                channel_counts[chunk_id] = channel_counts.get(chunk_id, 0) + 1

        combined = [
            SearchHit(
                chunk=hits_by_id[chunk_id].chunk,
                score=score + (0.05 * max(channel_counts[chunk_id] - 1, 0)),
                channel="hybrid",
            )
            for chunk_id, score in scores.items()
        ]
        combined.sort(key=lambda hit: hit.score, reverse=True)
        return combined
