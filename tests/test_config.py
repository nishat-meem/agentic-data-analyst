from pathlib import Path

import pytest

from app.config import Settings


def test_empty_env_value_means_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_NUM_GPU", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_NUM_GPU=\nOLLAMA_MODEL=qwen3:8b\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.llm_num_gpu is None
    assert settings.ollama_model == "qwen3:8b"


def test_num_gpu_zero_means_cpu_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_NUM_GPU", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_NUM_GPU=0\n", encoding="utf-8")

    assert Settings(_env_file=env_file).llm_num_gpu == 0
