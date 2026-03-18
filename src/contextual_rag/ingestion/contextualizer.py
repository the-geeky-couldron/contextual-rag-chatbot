from __future__ import annotations

from contextual_rag.clients.ollama import OllamaClient
from contextual_rag.config import ChunkingSettings, ModelSettings
from contextual_rag.utils.logging_utils import get_logger
from contextual_rag.utils.text import normalize_whitespace


class OllamaContextualizer:
    def __init__(
        self,
        ollama_client: OllamaClient,
        model_settings: ModelSettings,
        chunking: ChunkingSettings,
    ) -> None:
        self._ollama_client = ollama_client
        self._model_settings = model_settings
        self._chunking = chunking
        self._logger = get_logger(self.__class__.__name__)

    def contextualize(self, document_text: str, chunk_text: str, title: str) -> str:
        bounded_document = self._bounded_document_text(document_text)
        prompt = (
            "<document>\n"
            f"Title: {title}\n"
            f"{bounded_document}\n"
            "</document>\n"
            "Here is the chunk we want to situate within the whole document\n"
            "<chunk>\n"
            f"{chunk_text}\n"
            "</chunk>\n"
            "Please give a short succinct context to situate this chunk within the overall "
            "document for the purposes of improving search retrieval of the chunk. "
            "Answer only with the succinct context and nothing else."
        )
        self._logger.info(
            "Generating contextual prefix for chunk of size %s chars",
            len(chunk_text),
        )
        response = self._ollama_client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You create short, factual chunk-level context for contextual retrieval. "
                        "Do not answer the user's question. Do not explain your process."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            model=self._model_settings.generation_model,
            temperature=0.0,
        )
        return normalize_whitespace(response)

    def _bounded_document_text(self, document_text: str) -> str:
        limit = self._chunking.contextual_document_char_limit
        if len(document_text) <= limit:
            return document_text
        head = document_text[: limit // 2]
        tail = document_text[-(limit // 2) :]
        self._logger.info(
            "Document text exceeded context limit; using bounded head/tail window (%s chars)",
            limit,
        )
        return f"{head}\n...\n{tail}"
