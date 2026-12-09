from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings, detect_env_issues


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "LLM_PROVIDER",
        "OPENROUTER_API_KEY",
        "DATABASE_URL",
        "OLLAMA_LLM_MODEL",
        "OLLAMA_VLM_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "ollama"
    assert settings.database_url == "postgresql://maintidoc:maintidoc@127.0.0.1:5432/maintidoc"
    assert settings.ollama_llm_model == "qwen2.5:7b-instruct-q3_K_M"
    assert settings.ollama_vlm_model == "qwen2.5vl:3b"
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.embedding_batch_size == 16
    assert settings.embedding_max_length == 1024
    assert settings.pgvector_text_table == "maintidoc_text"
    assert settings.pgvector_image_table == "maintidoc_images"
    assert settings.pgvector_text_dim == 1024
    assert settings.pgvector_image_dim == 512
    assert settings.pgvector_hybrid_search is True
    assert settings.pgvector_text_search_config == "french"
    assert settings.media_dir == Path("data/media")
    assert settings.pdf_path == Path("data/pdf/document.pdf")
    assert settings.models_dir == Path("models")


def test_provider_switch_to_openrouter() -> None:
    settings = Settings(_env_file=None, llm_provider="openrouter", openrouter_api_key="sk-test")

    assert settings.llm_provider == "openrouter"
    assert settings.openrouter_api_key == "sk-test"


def test_missing_openrouter_key_raises() -> None:
    with pytest.raises(ValidationError, match="OPENROUTER_API_KEY"):
        Settings(_env_file=None, llm_provider="openrouter", openrouter_api_key="")


def test_openrouter_defaults_are_not_the_dead_qwen25_models() -> None:
    # M8 section 2.1: qwen-2.5-7b-instruct / qwen-2.5-vl-3b-instruct 404 on
    # OpenRouter -- guard against ever reverting to them by accident.
    settings = Settings(_env_file=None, llm_provider="openrouter", openrouter_api_key="sk-test")
    assert settings.openrouter_llm_model == "qwen/qwen3-30b-a3b-instruct-2507"
    assert settings.openrouter_vlm_model == "qwen/qwen3-vl-8b-instruct"
    assert "2.5" not in settings.openrouter_llm_model
    assert "2.5" not in settings.openrouter_vlm_model


def test_detect_env_issues_flags_duplicate_keys(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_API_KEY=sk-first\nLLM_PROVIDER=ollama\nOPENROUTER_API_KEY=\n",
        encoding="utf-8",
    )
    issues = detect_env_issues(env_file)
    assert len(issues) == 1
    assert "OPENROUTER_API_KEY" in issues[0]
    assert "sk-first" not in issues[0]


def test_detect_env_issues_flags_empty_key_with_openrouter_provider(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_PROVIDER=openrouter\nOPENROUTER_API_KEY=\n", encoding="utf-8")
    issues = detect_env_issues(env_file)
    assert any("OPENROUTER_API_KEY" in issue for issue in issues)


def test_detect_env_issues_no_issues_on_clean_env(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_PROVIDER=ollama\nDATABASE_URL=postgresql://x\n", encoding="utf-8")
    assert detect_env_issues(env_file) == []


def test_detect_env_issues_missing_file_returns_empty(tmp_path: Path) -> None:
    assert detect_env_issues(tmp_path / "does_not_exist.env") == []
