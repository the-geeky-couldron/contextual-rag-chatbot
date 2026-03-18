from __future__ import annotations

import json
import time
from typing import Any

import requests

from contextual_rag.config import ModelSettings
from contextual_rag.utils.logging_utils import get_logger


class OllamaClient:
    def __init__(self, settings: ModelSettings) -> None:
        self._settings = settings
        self._base_url = settings.ollama_base_url.rstrip("/")
        self._session = requests.Session()
        self._logger = get_logger(self.__class__.__name__)

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        active_model = model or self._settings.embedding_model
        self._logger.info("Embedding %s text item(s) with model=%s", len(texts), active_model)
        response = self._post(
            "/api/embed",
            {"model": active_model, "input": texts},
        )
        embeddings = response.get("embeddings")
        if embeddings is None and "embedding" in response:
            embeddings = [response["embedding"]]
        if not embeddings:
            raise RuntimeError("Ollama did not return embeddings.")
        if embeddings and isinstance(embeddings[0], (int, float)):
            return [list(embeddings)]
        return [list(item) for item in embeddings]

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> str:
        active_model = model or self._settings.generation_model
        self._logger.info(
            "Calling Ollama chat model=%s with %s message(s)",
            active_model,
            len(messages),
        )
        payload: dict[str, Any] = {
            "model": active_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if json_mode:
            payload["format"] = "json"
        response = self._post("/api/chat", payload)
        message = response.get("message", {})
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Ollama chat response did not include text content.")
        return content.strip()

    def ensure_model_available(self, model_name: str) -> None:
        self._logger.info("Checking Ollama model availability for %s", model_name)
        response = self._post("/api/show", {"name": model_name})
        if not response:
            raise RuntimeError(f"Model {model_name} is not available in Ollama.")

    def healthcheck(self) -> bool:
        url = f"{self._base_url}/api/tags"
        try:
            response = self._session.get(url, timeout=self._settings.request_timeout_seconds)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Ollama healthcheck failed for {url}: {exc}") from exc
        return True

    def parse_json_response(self, text: str) -> dict[str, Any]:
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Failed to parse Ollama JSON response: {text}") from exc

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        last_error: Exception | None = None
        for attempt in range(1, self._settings.max_retries + 1):
            try:
                response = self._session.post(
                    url,
                    json=payload,
                    timeout=self._settings.request_timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()
                if isinstance(data, dict) and data.get("error"):
                    raise RuntimeError(str(data["error"]))
                return data
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                last_error = exc
                if attempt == self._settings.max_retries:
                    break
                sleep_seconds = self._settings.retry_backoff_seconds * attempt
                self._logger.warning(
                    "Ollama request failed (attempt %s/%s): %s. Retrying in %.1fs",
                    attempt,
                    self._settings.max_retries,
                    exc,
                    sleep_seconds,
                )
                time.sleep(sleep_seconds)
        raise RuntimeError(f"Request to Ollama failed for {url}: {last_error}") from last_error
