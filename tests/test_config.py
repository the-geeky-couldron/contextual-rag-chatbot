from __future__ import annotations

from pathlib import Path

from contextual_rag.config import AppConfig


def test_config_loads_env_file(monkeypatch, tmp_path: Path) -> None:
    project_root = tmp_path / "app"
    src_dir = project_root / "src" / "contextual_rag"
    src_dir.mkdir(parents=True)
    (project_root / "main.py").write_text("", encoding="utf-8")
    (project_root / ".env").write_text(
        "APP_PORT=9100\nOLLAMA_GENERATION_MODEL=gemma3-rag:12b\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(project_root)
    monkeypatch.delenv("APP_PORT", raising=False)
    monkeypatch.delenv("OLLAMA_GENERATION_MODEL", raising=False)

    config = AppConfig.from_env()

    assert config.api.port == 9100
    assert config.models.generation_model == "gemma3-rag:12b"
