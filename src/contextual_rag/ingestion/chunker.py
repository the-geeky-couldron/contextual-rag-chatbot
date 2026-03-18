from __future__ import annotations

from contextual_rag.utils.logging_utils import get_logger
from contextual_rag.utils.text import tokenize, untokenize


class TokenChunker:
    def __init__(self, chunk_size_tokens: int, chunk_overlap_tokens: int) -> None:
        if chunk_size_tokens <= chunk_overlap_tokens:
            raise ValueError("chunk_size_tokens must be greater than chunk_overlap_tokens")
        self._chunk_size_tokens = chunk_size_tokens
        self._chunk_overlap_tokens = chunk_overlap_tokens
        self._logger = get_logger(self.__class__.__name__)

    def split(self, text: str) -> list[str]:
        tokens = tokenize(text)
        if not tokens:
            return []
        chunks: list[str] = []
        step = self._chunk_size_tokens - self._chunk_overlap_tokens
        for start_index in range(0, len(tokens), step):
            chunk_tokens = tokens[start_index : start_index + self._chunk_size_tokens]
            chunk_text = untokenize(chunk_tokens)
            if chunk_text:
                chunks.append(chunk_text)
        self._logger.info("Split text into %s chunk(s)", len(chunks))
        return chunks
