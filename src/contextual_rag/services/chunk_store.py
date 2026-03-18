from __future__ import annotations

import json
from pathlib import Path

from contextual_rag.domain.models import ChunkRecord
from contextual_rag.utils.logging_utils import get_logger


class JsonlChunkStore:
    def __init__(self, file_path: Path) -> None:
        self._file_path = file_path
        self._file_path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = get_logger(self.__class__.__name__)

    def load_all(self) -> list[ChunkRecord]:
        if not self._file_path.exists():
            return []
        chunks: list[ChunkRecord] = []
        for line in self._file_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            chunks.append(ChunkRecord.from_dict(json.loads(line)))
        self._logger.info("Loaded %s chunk(s) from %s", len(chunks), self._file_path)
        return chunks

    def load_document_chunks(self, document_id: str) -> list[ChunkRecord]:
        return [chunk for chunk in self.load_all() if chunk.document_id == document_id]

    def delete_document_chunks(self, document_ids: list[str]) -> int:
        if not document_ids or not self._file_path.exists():
            return 0

        document_id_set = set(document_ids)
        existing_chunks = self.load_all()
        remaining = [chunk for chunk in existing_chunks if chunk.document_id not in document_id_set]
        removed_count = len(existing_chunks) - len(remaining)
        self._write_all(remaining)
        self._logger.info(
            "Deleted %s chunk(s) for %s document(s)",
            removed_count,
            len(document_id_set),
        )
        return removed_count

    def document_hash(self, document_id: str) -> str | None:
        document_chunks = self.load_document_chunks(document_id)
        if not document_chunks:
            return None
        return document_chunks[0].document_hash or None

    def save_many(self, chunks: list[ChunkRecord]) -> None:
        existing = {chunk.chunk_id: chunk for chunk in self.load_all()}
        for chunk in chunks:
            existing[chunk.chunk_id] = chunk
        ordered_chunks = sorted(
            existing.values(),
            key=lambda item: (item.source_path, item.chunk_index),
        )
        self._write_all(ordered_chunks)
        self._logger.info("Saved %s total chunk(s) into %s", len(ordered_chunks), self._file_path)

    def _write_all(self, chunks: list[ChunkRecord]) -> None:
        temp_path = self._file_path.with_suffix(".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk.to_dict(), ensure_ascii=True) + "\n")
        temp_path.replace(self._file_path)
