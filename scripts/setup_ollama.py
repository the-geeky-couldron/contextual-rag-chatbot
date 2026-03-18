from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create and validate Ollama models for the RAG chatbot"
    )
    parser.add_argument("--base-model", default="gemma3:12b", help="Base Ollama model to wrap")
    parser.add_argument(
        "--custom-model",
        default="gemma3-rag:12b",
        help="Name of the custom RAG-aware Ollama model to create",
    )
    parser.add_argument(
        "--embedding-model",
        default="nomic-embed-text",
        help="Embedding model to pull and validate",
    )
    parser.add_argument(
        "--reranker-model",
        default="gemma3:12b",
        help="Reranker model to validate and use at query time",
    )
    parser.add_argument(
        "--ollama-host",
        default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Ollama server base URL",
    )
    return parser


def render_modelfile(base_model: str) -> str:
    system_prompt = (
        "You are a retrieval-augmented assistant used in a hybrid contextual RAG "
        "pipeline. Always prioritize retrieved evidence, avoid hallucinations, "
        "and explicitly say when the answer is not grounded in the supplied "
        "context. When sources are available, cite them."
    )
    return f"""FROM {base_model}
PARAMETER num_ctx 8192
PARAMETER temperature 0.1
SYSTEM {system_prompt}
"""


def run_command(command: list[str], logger) -> None:
    logger.info("Running command: %s", " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    ollama_module = importlib.import_module("contextual_rag.clients.ollama")
    config_module = importlib.import_module("contextual_rag.config")
    logging_module = importlib.import_module("contextual_rag.utils.logging_utils")
    ollama_client_class = ollama_module.OllamaClient
    app_config_class = config_module.AppConfig
    configure_logging = logging_module.configure_logging
    get_logger = logging_module.get_logger

    parser = build_parser()
    args = parser.parse_args()

    config = app_config_class.from_env()
    configure_logging(config.paths.logs_dir)
    logger = get_logger("setup_ollama")

    modelfile_path = PROJECT_ROOT / "ollama" / "Modelfile"
    modelfile_path.parent.mkdir(parents=True, exist_ok=True)
    modelfile_contents = render_modelfile(args.base_model)
    modelfile_path.write_text(modelfile_contents, encoding="utf-8")
    logger.info("Wrote Modelfile to %s", modelfile_path)

    run_command(["ollama", "pull", args.base_model], logger)
    run_command(["ollama", "pull", args.embedding_model], logger)
    run_command(["ollama", "pull", args.reranker_model], logger)
    run_command(["ollama", "create", args.custom_model, "-f", str(modelfile_path)], logger)

    os.environ["OLLAMA_BASE_URL"] = args.ollama_host
    os.environ["OLLAMA_GENERATION_MODEL"] = args.custom_model
    os.environ["OLLAMA_EMBEDDING_MODEL"] = args.embedding_model
    os.environ["OLLAMA_RERANKER_MODEL"] = args.reranker_model

    ollama_client = ollama_client_class(app_config_class.from_env().models)
    ollama_client.healthcheck()
    ollama_client.ensure_model_available(args.custom_model)
    ollama_client.ensure_model_available(args.embedding_model)
    ollama_client.ensure_model_available(args.reranker_model)

    embedding = ollama_client.embed(["Hybrid contextual retrieval validation text."])[0]
    logger.info("Validated embedding dimension size=%s", len(embedding))

    answer = ollama_client.chat(
        [
            {"role": "system", "content": "Reply in one short sentence."},
            {"role": "user", "content": "Confirm the model is ready for contextual RAG."},
        ],
        model=args.custom_model,
        temperature=0.0,
    )
    logger.info("Validated generation response: %s", answer)
    print(
        "Created "
        f"{args.custom_model}, verified embeddings with {args.embedding_model}, "
        f"and validated reranking with {args.reranker_model}."
    )


if __name__ == "__main__":
    main()
