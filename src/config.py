from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value is not None and value.strip() else default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _env_optional_int(name: str, default: int | None) -> int | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return float(value)


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value) if value is not None and value.strip() else default


@dataclass(frozen=True)
class Settings:
    """Central runtime configuration with CLIPPER_* environment-variable overrides."""

    projects_dir: Path = BASE_DIR / "proyectos"

    # Whisper (RTX 5070 Ti)
    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "cuda"
    whisper_compute_type: str = "float16"

    # Local Ollama
    ollama_url: str = "http://localhost:11434/api/chat"
    ollama_model: str = "qwen3.5-clips:latest"
    # Keep the context bounded so model + KV cache fit comfortably in 16 GB VRAM
    ollama_num_ctx: int = 8192
    ollama_temperature: float = 0.2

    # Clip selection
    default_min_score: int = 7
    default_max_clips: int | None = None

    # Vertical rendering (9:16) and split-screen layout
    out_width: int = 1080
    out_height: int = 1920
    split_top_height: int = 960
    split_bottom_height: int = 960
    default_layout: str = "auto"  # "auto", "split", "standard"

    # NVIDIA NVENC encoding (RTX 5070 Ti)
    nvenc_codec: str = "h264_nvenc"
    nvenc_preset: str = "p4"
    nvenc_cq: str = "19"
    audio_loudnorm: str = "loudnorm=I=-14:TP=-1.5:LRA=11"

    @classmethod
    def from_env(cls) -> Settings:
        """Build a Settings instance applying any non-empty CLIPPER_* env overrides."""
        defaults = cls()
        return cls(
            projects_dir=_env_path("CLIPPER_PROJECTS_DIR", defaults.projects_dir),
            whisper_model=_env_str("CLIPPER_WHISPER_MODEL", defaults.whisper_model),
            whisper_device=_env_str("CLIPPER_WHISPER_DEVICE", defaults.whisper_device),
            whisper_compute_type=_env_str("CLIPPER_WHISPER_COMPUTE_TYPE", defaults.whisper_compute_type),
            ollama_url=_env_str("CLIPPER_OLLAMA_URL", defaults.ollama_url),
            ollama_model=_env_str("CLIPPER_OLLAMA_MODEL", defaults.ollama_model),
            ollama_num_ctx=_env_int("CLIPPER_OLLAMA_NUM_CTX", defaults.ollama_num_ctx),
            ollama_temperature=_env_float("CLIPPER_OLLAMA_TEMPERATURE", defaults.ollama_temperature),
            default_min_score=_env_int("CLIPPER_DEFAULT_MIN_SCORE", defaults.default_min_score),
            default_max_clips=_env_optional_int("CLIPPER_DEFAULT_MAX_CLIPS", defaults.default_max_clips),
            out_width=_env_int("CLIPPER_OUT_WIDTH", defaults.out_width),
            out_height=_env_int("CLIPPER_OUT_HEIGHT", defaults.out_height),
            split_top_height=_env_int("CLIPPER_SPLIT_TOP_HEIGHT", defaults.split_top_height),
            split_bottom_height=_env_int("CLIPPER_SPLIT_BOTTOM_HEIGHT", defaults.split_bottom_height),
            default_layout=_env_str("CLIPPER_DEFAULT_LAYOUT", defaults.default_layout),
            nvenc_codec=_env_str("CLIPPER_NVENC_CODEC", defaults.nvenc_codec),
            nvenc_preset=_env_str("CLIPPER_NVENC_PRESET", defaults.nvenc_preset),
            nvenc_cq=_env_str("CLIPPER_NVENC_CQ", defaults.nvenc_cq),
            audio_loudnorm=_env_str("CLIPPER_AUDIO_LOUDNORM", defaults.audio_loudnorm),
        )


settings = Settings.from_env()

# Backward-compatible module-level constants
PROJECTS_DIR = settings.projects_dir
WHISPER_MODEL = settings.whisper_model
WHISPER_DEVICE = settings.whisper_device
WHISPER_COMPUTE_TYPE = settings.whisper_compute_type
OLLAMA_URL = settings.ollama_url
OLLAMA_MODEL = settings.ollama_model
OLLAMA_NUM_CTX = settings.ollama_num_ctx
OLLAMA_TEMPERATURE = settings.ollama_temperature
DEFAULT_MIN_SCORE = settings.default_min_score
DEFAULT_MAX_CLIPS = settings.default_max_clips
OUT_WIDTH = settings.out_width
OUT_HEIGHT = settings.out_height
SPLIT_TOP_HEIGHT = settings.split_top_height
SPLIT_BOTTOM_HEIGHT = settings.split_bottom_height
DEFAULT_LAYOUT = settings.default_layout
NVENC_CODEC = settings.nvenc_codec
NVENC_PRESET = settings.nvenc_preset
NVENC_CQ = settings.nvenc_cq
AUDIO_LOUDNORM = settings.audio_loudnorm
