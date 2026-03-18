from __future__ import annotations

import argparse
import importlib

from contextual_rag.app import ApplicationContainer
from contextual_rag.config import AppConfig
from contextual_rag.utils.logging_utils import get_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Structured hybrid contextual RAG chatbot")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest markdown, docx, and image files")
    ingest_parser.add_argument("paths", nargs="+", help="File or directory paths to ingest")

    ask_parser = subparsers.add_parser("ask", help="Run a single question against the indexed data")
    ask_parser.add_argument("query", help="Question to ask")

    subparsers.add_parser("chat", help="Start interactive chat")

    subparsers.add_parser("ui", help="Start the Streamlit web UI")

    serve_parser = subparsers.add_parser("serve", help="Run the production API service")
    serve_parser.add_argument("--host", help="Host interface to bind")
    serve_parser.add_argument("--port", type=int, help="Port to bind")
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable autoreload for development",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logger = get_logger("cli")

    if args.command == "ingest":
        container = ApplicationContainer()
        try:
            ingested_count = container.ingestion_service.ingest_paths(args.paths)
            print(f"Ingested {ingested_count} chunk(s).")
            logger.info("CLI ingest completed with %s chunk(s)", ingested_count)
        finally:
            container.close()
        return

    if args.command == "ask":
        container = ApplicationContainer()
        try:
            response = container.chatbot.ask(args.query)
            print(response.answer)
            logger.info("CLI ask completed")
        finally:
            container.close()
        return

    if args.command == "ui":
        import subprocess
        import sys
        from pathlib import Path

        ui_path = Path(__file__).resolve().parent / "ui.py"
        logger.info("Starting Streamlit UI...")
        try:
            subprocess.run([sys.executable, "-m", "streamlit", "run", str(ui_path)])
        except KeyboardInterrupt:
            logger.info("Streamlit UI stopped.")
        return

    if args.command == "serve":
        uvicorn = importlib.import_module("uvicorn")
        config = AppConfig.from_env()
        host = args.host or config.api.host
        port = args.port or config.api.port
        logger.info("Starting API server on %s:%s", host, port)
        uvicorn.run(
            "contextual_rag.api:create_api",
            factory=True,
            host=host,
            port=port,
            reload=args.reload,
        )
        return

    logger.info("Starting interactive chat session")
    container = ApplicationContainer()
    history: list[dict[str, str]] = []
    try:
        while True:
            try:
                query = input("You: ").strip()
            except EOFError:
                print()
                break
            if not query:
                continue
            if query.lower() in {"exit", "quit"}:
                break
            response = container.chatbot.ask(query, conversation_history=history)
            print(f"Bot: {response.answer}\n")
            history.extend(
                [
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": response.answer},
                ]
            )
    finally:
        container.close()
