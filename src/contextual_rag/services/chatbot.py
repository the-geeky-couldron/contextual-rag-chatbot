from __future__ import annotations

from contextual_rag.clients.ollama import OllamaClient
from contextual_rag.config import GenerationSettings, ModelSettings, RetrievalSettings
from contextual_rag.domain.models import ChatResponse, SearchHit
from contextual_rag.retrieval.bm25 import BM25Index
from contextual_rag.retrieval.hybrid import HybridRetriever
from contextual_rag.utils.logging_utils import get_logger
from contextual_rag.utils.text import normalize_whitespace


class AnswerGenerator:
    def __init__(
        self,
        ollama_client: OllamaClient,
        model_settings: ModelSettings,
        generation_settings: GenerationSettings,
    ) -> None:
        self._ollama_client = ollama_client
        self._model_settings = model_settings
        self._generation_settings = generation_settings
        self._logger = get_logger(self.__class__.__name__)

    def generate(
        self,
        query: str,
        contexts: list[str],
        conversation_history: list[dict[str, str]] | None = None,
    ) -> str:
        selected_contexts: list[str] = []
        total_characters = 0
        for context in contexts:
            if len(selected_contexts) >= self._generation_settings.answer_max_context_chunks:
                break
            projected = total_characters + len(context)
            if (
                selected_contexts
                and projected > self._generation_settings.answer_max_context_characters
            ):
                break
            selected_contexts.append(context)
            total_characters = projected

        conversation_block = self._format_conversation_history(conversation_history)
        context_block = "\n\n".join(selected_contexts)
        self._logger.info("Generating answer with %s context chunk(s)", len(selected_contexts))
        return self._ollama_client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a grounded RAG assistant. Answer only from the provided context. "
                        "If the answer is not present, say that the information could not be found "
                        "in the indexed documents. Use conversation history only to resolve "
                        "references like 'that', 'it', or 'the earlier doc'. Cite sources "
                        "using the source path when possible."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{query}\n\n"
                        f"Conversation history:\n{conversation_block}\n\n"
                        f"Retrieved context:\n{context_block}\n\n"
                        "Provide a concise answer followed by a short Sources section."
                    ),
                },
            ],
            model=self._model_settings.generation_model,
            temperature=self._generation_settings.answer_temperature,
        )

    def _format_conversation_history(
        self,
        conversation_history: list[dict[str, str]] | None,
    ) -> str:
        if not conversation_history:
            return "No prior conversation."

        turns = conversation_history[-self._generation_settings.conversation_turn_window :]
        formatted_turns = []
        for turn in turns:
            role = turn.get("role", "user").strip() or "user"
            content = normalize_whitespace(turn.get("content", ""))
            if not content:
                continue
            formatted_turns.append(f"{role}: {content}")
        return "\n".join(formatted_turns) if formatted_turns else "No prior conversation."


class RAGChatbot:
    def __init__(
        self,
        retriever: HybridRetriever,
        answer_generator: AnswerGenerator,
        bm25_index: BM25Index,
        retrieval_settings: RetrievalSettings,
    ) -> None:
        self._retriever = retriever
        self._answer_generator = answer_generator
        self._bm25_index = bm25_index
        self._retrieval_settings = retrieval_settings
        self._logger = get_logger(self.__class__.__name__)

    def ask(
        self,
        query: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> ChatResponse:
        self._logger.info("Received user query: %s", query)
        retrieval_query = self._build_retrieval_query(query, conversation_history)
        hits = self._retriever.retrieve(retrieval_query)
        if not hits:
            answer = (
                "I could not find relevant evidence in the indexed documents to answer "
                "that question."
            )
            return ChatResponse(answer=answer, hits=[])

        contexts = self._build_context_blocks(hits)
        answer = self._answer_generator.generate(query, contexts, conversation_history)
        self._logger.info("Generated answer with %s retrieved hit(s)", len(hits))
        return ChatResponse(answer=answer, hits=hits)

    def _build_retrieval_query(
        self,
        query: str,
        conversation_history: list[dict[str, str]] | None,
    ) -> str:
        if not conversation_history:
            return query

        recent_user_turns = [
            normalize_whitespace(turn.get("content", ""))
            for turn in conversation_history[-self._retrieval_settings.query_history_turns * 2 :]
            if turn.get("role") == "user"
        ]
        recent_user_turns = [turn for turn in recent_user_turns if turn]
        if not recent_user_turns:
            return query
        return normalize_whitespace(" ".join([*recent_user_turns, query]))

    def _build_context_blocks(self, hits: list[SearchHit]) -> list[str]:
        expanded_hits = self._expand_hits_with_neighbors(hits)
        return [self._format_context_block(hit) for hit in expanded_hits]

    def _expand_hits_with_neighbors(self, hits: list[SearchHit]) -> list[SearchHit]:
        expanded_hits: list[SearchHit] = []
        seen_chunk_ids: set[str] = set()

        for hit in hits:
            if hit.chunk.chunk_id not in seen_chunk_ids:
                expanded_hits.append(hit)
                seen_chunk_ids.add(hit.chunk.chunk_id)

            for neighbor in self._bm25_index.get_neighbor_chunks(
                hit.chunk.document_id,
                hit.chunk.chunk_index,
                self._retrieval_settings.context_window,
            ):
                if neighbor.chunk_id in seen_chunk_ids:
                    continue
                expanded_hits.append(SearchHit(chunk=neighbor, score=hit.score, channel="context"))
                seen_chunk_ids.add(neighbor.chunk_id)
        return expanded_hits

    def _format_context_block(self, hit: SearchHit) -> str:
        return (
            f"[source={hit.chunk.source_path} | title={hit.chunk.title} | "
            f"chunk={hit.chunk.chunk_index} | "
            f"channel={hit.channel}]\n"
            f"Context: {hit.chunk.context_text}\n"
            f"Chunk: {hit.chunk.raw_text}"
        )
