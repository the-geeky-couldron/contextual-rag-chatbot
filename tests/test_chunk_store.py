from __future__ import annotations

from pathlib import Path

from contextual_rag.domain.models import ChunkRecord
from contextual_rag.services.chunk_store import JsonlChunkStore


def test_chunk_store_replaces_document_chunks(tmp_path: Path) -> None:
    store = JsonlChunkStore(tmp_path / "chunks.jsonl")
    original = ChunkRecord(
        chunk_id="chunk-1",
        document_id="doc-1",
        document_hash="hash-a",
        source_path="/tmp/doc.md",
        title="Doc",
        chunk_index=0,
        raw_text="hello",
        context_text="context",
        contextualized_text="context hello",
    )
    replacement = ChunkRecord(
        chunk_id="chunk-2",
        document_id="doc-1",
        document_hash="hash-b",
        source_path="/tmp/doc.md",
        title="Doc",
        chunk_index=0,
        raw_text="updated",
        context_text="context",
        contextualized_text="context updated",
    )

    store.save_many([original])
    removed = store.delete_document_chunks(["doc-1"])
    store.save_many([replacement])

    all_chunks = store.load_all()
    assert removed == 1
    assert len(all_chunks) == 1
    assert all_chunks[0].document_hash == "hash-b"
