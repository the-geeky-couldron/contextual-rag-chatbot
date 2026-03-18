from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class DocumentContent:
    document_id: str
    source_path: str
    title: str
    text: str
    extracted_image_text: str


@dataclass
class ChunkRecord:
    chunk_id: str
    document_id: str
    document_hash: str
    source_path: str
    title: str
    chunk_index: int
    raw_text: str
    context_text: str
    contextualized_text: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ChunkRecord:
        return cls(
            chunk_id=str(payload["chunk_id"]),
            document_id=str(payload["document_id"]),
            document_hash=str(payload.get("document_hash", "")),
            source_path=str(payload["source_path"]),
            title=str(payload["title"]),
            chunk_index=int(str(payload["chunk_index"])),
            raw_text=str(payload["raw_text"]),
            context_text=str(payload["context_text"]),
            contextualized_text=str(payload["contextualized_text"]),
        )


@dataclass
class SearchHit:
    chunk: ChunkRecord
    score: float
    channel: str


@dataclass
class ChatResponse:
    answer: str
    hits: list[SearchHit]
