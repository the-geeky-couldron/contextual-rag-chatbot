from __future__ import annotations

from contextual_rag.clients.ollama import OllamaClient
from contextual_rag.domain.models import SearchHit
from contextual_rag.utils.logging_utils import get_logger


class OllamaReranker:
    def __init__(self, ollama_client: OllamaClient, reranker_model: str | None = None) -> None:
        self._ollama_client = ollama_client
        self._reranker_model = reranker_model
        self._logger = get_logger(self.__class__.__name__)

    def rerank(self, query: str, candidates: list[SearchHit], limit: int) -> list[SearchHit]:
        if not candidates:
            return []

        numbered_candidates = []
        for index, candidate in enumerate(candidates):
            snippet = candidate.chunk.contextualized_text[:1200]
            numbered_candidates.append(
                f"[{index}] source={candidate.chunk.source_path}\n{snippet}"
            )

        prompt = (
            "Rank the candidate chunks by how useful they are for answering the query.\n"
            f"Query: {query}\n\n"
            "Return valid JSON only in the form {\"ranked_indexes\": [0, 3, 1]}.\n"
            "Do not include explanations.\n\n"
            "Candidates:\n"
            + "\n\n".join(numbered_candidates)
        )

        self._logger.info("Reranking %s candidate chunk(s)", len(candidates))
        try:
            response_text = self._ollama_client.chat(
                [
                    {
                        "role": "system",
                        "content": "You are a retrieval reranker. Return only JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
                model=self._reranker_model,
                temperature=0.0,
                json_mode=True,
            )
            payload = self._ollama_client.parse_json_response(response_text)
            ranked_indexes = payload.get("ranked_indexes", [])
            ranked_hits: list[SearchHit] = []
            seen_indexes: set[int] = set()
            for rank_index in ranked_indexes:
                candidate_index = int(rank_index)
                if candidate_index in seen_indexes:
                    continue
                if 0 <= candidate_index < len(candidates):
                    seen_indexes.add(candidate_index)
                    ranked_hits.append(candidates[candidate_index])

            if ranked_hits:
                return ranked_hits[:limit]
        except Exception as exc:  # noqa: BLE001
            self._logger.warning("Reranking failed, falling back to fused order: %s", exc)
        return candidates[:limit]
