"""Unit tests for app.config Settings and get_settings."""
from __future__ import annotations

from pathlib import Path

from app.config import Settings, get_settings


def test_resolved_llm_provider_autoWithOpenaiKey_returnsOpenai(tmp_path: Path):
    # Given
    settings = Settings(
        data_dir=tmp_path / "data",
        llm_provider="auto",
        openai_api_key="sk-test",
        gemini_api_key="gem-test",
        anthropic_api_key="ant-test",
    )

    # When
    actual_provider = settings.resolved_llm_provider()

    # Then
    assert actual_provider == "openai"


def test_resolved_llm_provider_autoWithGeminiKey_returnsGemini(tmp_path: Path):
    # Given
    settings = Settings(
        data_dir=tmp_path / "data",
        llm_provider="auto",
        openai_api_key="",
        gemini_api_key="gem-test",
        anthropic_api_key="ant-test",
    )

    # When
    actual_provider = settings.resolved_llm_provider()

    # Then
    assert actual_provider == "gemini"


def test_resolved_llm_provider_autoWithAnthropicKey_returnsAnthropic(tmp_path: Path):
    # Given
    settings = Settings(
        data_dir=tmp_path / "data",
        llm_provider="auto",
        openai_api_key="",
        gemini_api_key="",
        anthropic_api_key="ant-test",
    )

    # When
    actual_provider = settings.resolved_llm_provider()

    # Then
    assert actual_provider == "anthropic"


def test_resolved_llm_provider_autoWithNoKeys_returnsGrounded(tmp_path: Path):
    # Given
    settings = Settings(
        data_dir=tmp_path / "data",
        llm_provider="auto",
        openai_api_key="",
        gemini_api_key="",
        anthropic_api_key="",
    )

    # When
    actual_provider = settings.resolved_llm_provider()

    # Then
    assert actual_provider == "grounded"


def test_get_settings_customDataDirEnv_createsDirectoriesAndReturnsSettings(tmp_path: Path, monkeypatch):
    # Given
    expected_dir = (tmp_path / "env_data").resolve()
    monkeypatch.setenv("DATA_DIR", str(expected_dir))
    monkeypatch.setenv("QDRANT_URL", "")

    # When
    actual_settings = get_settings()

    # Then
    assert actual_settings.data_dir == expected_dir
    assert actual_settings.indexes_dir.is_dir()
    assert actual_settings.qdrant_local_path.is_dir()
