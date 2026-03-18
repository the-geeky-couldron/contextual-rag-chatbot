from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from contextual_rag.app import ApplicationContainer


class ConversationTurn(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class AskRequest(BaseModel):
    query: str = Field(min_length=1)
    conversation_history: list[ConversationTurn] = Field(default_factory=list)


class CitationResponse(BaseModel):
    source_path: str
    title: str
    chunk_index: int
    score: float
    channel: str


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]


class IngestRequest(BaseModel):
    paths: list[str] = Field(min_length=1)


class IngestResponse(BaseModel):
    ingested_chunks: int


@lru_cache(maxsize=1)
def get_container() -> ApplicationContainer:
    return ApplicationContainer()


def create_api() -> FastAPI:
    app = FastAPI(
        title="Hybrid Contextual RAG Chatbot",
        version="0.2.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    static_dir = Path(__file__).parent / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def serve_frontend() -> FileResponse:
        return FileResponse(str(static_dir / "index.html"))

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        try:
            return get_container().healthcheck()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/v1/ingest", response_model=IngestResponse)
    def ingest_documents(payload: IngestRequest) -> IngestResponse:
        try:
            ingested_chunks = get_container().ingestion_service.ingest_paths(payload.paths)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return IngestResponse(ingested_chunks=ingested_chunks)

    @app.post("/v1/ask", response_model=AskResponse)
    def ask_question(payload: AskRequest) -> AskResponse:
        try:
            response = get_container().chatbot.ask(
                payload.query,
                conversation_history=[turn.model_dump() for turn in payload.conversation_history],
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        citations = [
            CitationResponse(
                source_path=hit.chunk.source_path,
                title=hit.chunk.title,
                chunk_index=hit.chunk.chunk_index,
                score=hit.score,
                channel=hit.channel,
            )
            for hit in response.hits
        ]
        return AskResponse(answer=response.answer, citations=citations)

    @app.on_event("shutdown")
    def shutdown() -> None:
        if get_container.cache_info().currsize:
            get_container().close()
            get_container.cache_clear()

    return app
