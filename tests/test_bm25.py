from __future__ import annotations

from contextual_rag.domain.models import ChunkRecord
from contextual_rag.retrieval.bm25 import BM25Index


def test_bm25_exposes_neighbor_chunks() -> None:
    chunks = [
        ChunkRecord(
            chunk_id=f"chunk-{index}",
            document_id="doc-1",
            document_hash="hash-1",
            source_path="doc.md",
            title="Doc",
            chunk_index=index,
            raw_text=f"raw {index}",
            context_text="context",
            contextualized_text=f"context raw {index}",
        )
        for index in range(3)
    ]
    index = BM25Index(chunks)

    neighbors = index.get_neighbor_chunks("doc-1", 1, 1)

    assert [chunk.chunk_index for chunk in neighbors] == [0, 2]
