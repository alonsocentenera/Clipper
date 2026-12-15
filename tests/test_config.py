"""Unit tests for src/config.py Settings and environment overrides."""
from pathlib import Path

import pytest

from src import config
from src.config import Settings


def test_settings_defaults_preserve_target_hardware_and_model() -> None:
    defaults = Settings()
    assert defaults.ollama_model == "qwen3.5-clips:latest"
    assert defaults.whisper_model == "large-v3-turbo"
    assert defaults.whisper_device == "cuda"
    assert defaults.whisper_compute_type == "float16"
    assert defaults.nvenc_codec == "h264_nvenc"
    assert defaults.default_min_score == 7
    assert defaults.default_max_clips is None


def test_settings_from_env_applies_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CLIPPER_PROJECTS_DIR", str(tmp_path / "custom_projects"))
    monkeypatch.setenv("CLIPPER_OLLAMA_MODEL", "gemma3:27b")
    monkeypatch.setenv("CLIPPER_OLLAMA_URL", "http://127.0.0.1:11435/api/chat")
    monkeypatch.setenv("CLIPPER_OLLAMA_NUM_CTX", "16384")
    monkeypatch.setenv("CLIPPER_OLLAMA_TEMPERATURE", "0.35")
    monkeypatch.setenv("CLIPPER_DEFAULT_MIN_SCORE", "8")
    monkeypatch.setenv("CLIPPER_DEFAULT_MAX_CLIPS", "5")
    monkeypatch.setenv("CLIPPER_NVENC_CQ", "21")

    loaded = Settings.from_env()
    assert loaded.projects_dir == tmp_path / "custom_projects"
    assert loaded.ollama_model == "gemma3:27b"
    assert loaded.ollama_url == "http://127.0.0.1:11435/api/chat"
    assert loaded.ollama_num_ctx == 16384
    assert loaded.ollama_temperature == pytest.approx(0.35)
    assert loaded.default_min_score == 8
    assert loaded.default_max_clips == 5
    assert loaded.nvenc_cq == "21"


def test_settings_from_env_ignores_blank_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLIPPER_OLLAMA_MODEL", "   ")
    monkeypatch.setenv("CLIPPER_DEFAULT_MAX_CLIPS", "")

    loaded = Settings.from_env()
    assert loaded.ollama_model == "qwen3.5-clips:latest"
    assert loaded.default_max_clips is None


def test_module_level_constants_mirror_settings() -> None:
    assert config.OLLAMA_MODEL == config.settings.ollama_model
    assert config.PROJECTS_DIR == config.settings.projects_dir
    assert config.WHISPER_MODEL == config.settings.whisper_model
    assert config.NVENC_CODEC == config.settings.nvenc_codec
    assert config.DEFAULT_MIN_SCORE == config.settings.default_min_score
    assert config.DEFAULT_MAX_CLIPS == config.settings.default_max_clips
