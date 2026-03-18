from __future__ import annotations

import math
from collections import Counter, defaultdict

from contextual_rag.domain.models import ChunkRecord, SearchHit
from contextual_rag.utils.logging_utils import get_logger
from contextual_rag.utils.text import normalize_whitespace, tokenize


class BM25Index:
    def __init__(
        self,
        chunks: list[ChunkRecord] | None = None,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._logger = get_logger(self.__class__.__name__)
        self._k1 = k1
        self._b = b
        self._chunks: list[ChunkRecord] = []
        self._term_frequencies: list[Counter[str]] = []
        self._document_frequency: dict[str, int] = {}
        self._document_lengths: list[int] = []
        self._avg_document_length: float = 0.0
        self._chunk_by_id: dict[str, ChunkRecord] = {}
        self._chunks_by_document_id: dict[str, list[ChunkRecord]] = {}
        self.rebuild(chunks or [])

    def rebuild(self, chunks: list[ChunkRecord]) -> None:
        self._chunks = list(chunks)
        self._chunk_by_id = {chunk.chunk_id: chunk for chunk in self._chunks}
        self._chunks_by_document_id = defaultdict(list)
        self._term_frequencies = []
        self._document_lengths = []
        document_frequency: defaultdict[str, int] = defaultdict(int)

        for chunk in self._chunks:
            self._chunks_by_document_id[chunk.document_id].append(chunk)
            tokens = tokenize(self._searchable_text(chunk).lower())
            counter = Counter(tokens)
            self._term_frequencies.append(counter)
            self._document_lengths.append(len(tokens))
            for token in counter:
                document_frequency[token] += 1

        for document_chunks in self._chunks_by_document_id.values():
            document_chunks.sort(key=lambda item: item.chunk_index)

        self._document_frequency = dict(document_frequency)
        self._avg_document_length = (
            sum(self._document_lengths) / len(self._document_lengths)
            if self._document_lengths
            else 0.0
        )
        self._logger.info("Rebuilt BM25 index with %s chunk(s)", len(self._chunks))

    def get_neighbor_chunks(
        self,
        document_id: str,
        chunk_index: int,
        window: int,
    ) -> list[ChunkRecord]:
        if window <= 0:
            return []
        document_chunks = self._chunks_by_document_id.get(document_id, [])
        return [
            chunk
            for chunk in document_chunks
            if abs(chunk.chunk_index - chunk_index) <= window and chunk.chunk_index != chunk_index
        ]

    def _searchable_text(self, chunk: ChunkRecord) -> str:
        return normalize_whitespace(f"{chunk.title} {chunk.context_text} {chunk.raw_text}")

    def search(self, query: str, limit: int) -> list[SearchHit]:
        if limit <= 0 or not self._chunks:
            return []

        tokens = tokenize(query.lower())
        scores: list[tuple[float, ChunkRecord]] = []
        document_count = len(self._chunks)

        for index, chunk in enumerate(self._chunks):
            score = 0.0
            frequencies = self._term_frequencies[index]
            document_length = self._document_lengths[index]
            for token in tokens:
                frequency = frequencies.get(token, 0)
                if frequency == 0:
                    continue
                document_frequency = self._document_frequency.get(token, 0)
                idf = math.log(
                    1
                    + (
                        (document_count - document_frequency + 0.5)
                        / (document_frequency + 0.5)
                    )
                )
                numerator = frequency * (self._k1 + 1)
                denominator = frequency + self._k1 * (
                    1 - self._b + self._b * (document_length / max(self._avg_document_length, 1.0))
                )
                score += idf * (numerator / denominator)
            if score > 0:
                scores.append((score, chunk))

        scores.sort(key=lambda item: item[0], reverse=True)
        hits = [
            SearchHit(chunk=chunk, score=score, channel="bm25")
            for score, chunk in scores[:limit]
        ]
        self._logger.info("BM25 search returned %s hit(s)", len(hits))
        return hits
