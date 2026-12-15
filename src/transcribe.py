from __future__ import annotations

from collections.abc import Callable
import gc
import json
import os
from pathlib import Path
import site
import sys
from typing import Any

from src.config import WHISPER_COMPUTE_TYPE, WHISPER_DEVICE, WHISPER_MODEL
from src.process import atomic_write_text

# Populated lazily on first non-cached transcription so CLI startup stays fast.
WhisperModel: Any = None


def _get_whisper_model_cls() -> Any:
    if WhisperModel is not None:
        return WhisperModel
    from faster_whisper import WhisperModel as _WhisperModel

    return _WhisperModel


def _register_windows_cuda_dlls() -> None:
    """Register NVIDIA cuBLAS/cuDNN DLL folders so CTranslate2 can load them on Windows."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return

    site_dirs = [*site.getsitepackages(), sys.prefix, site.getusersitepackages()]
    for site_dir in site_dirs:
        for package in ("cublas", "cudnn"):
            bin_dir = Path(site_dir) / "nvidia" / package / "bin"
            if not bin_dir.is_dir():
                continue

            os.add_dll_directory(str(bin_dir))
            entries = [entry for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
            if str(bin_dir) not in entries:
                os.environ["PATH"] = os.pathsep.join([str(bin_dir), *entries])


def is_transcript_cached(project_dir: Path) -> bool:
    """Return True when non-empty transcript.json and words.json already exist."""
    transcript_path = project_dir / "transcript.json"
    words_path = project_dir / "words.json"
    return (
        transcript_path.exists()
        and words_path.exists()
        and transcript_path.stat().st_size > 0
        and words_path.stat().st_size > 0
    )


def transcribe_audio(
    audio_path: Path,
    project_dir: Path,
    on_progress: Callable[[float, float], None] | None = None,
) -> tuple[Path, Path]:
    """Transcribe audio into segment- and word-level JSON files via Faster-Whisper."""
    transcript_path = project_dir / "transcript.json"
    words_path = project_dir / "words.json"

    if is_transcript_cached(project_dir):
        return transcript_path, words_path

    _register_windows_cuda_dlls()
    model_cls = _get_whisper_model_cls()
    segments_data = []
    words_data = []
    model: Any = None
    try:
        model = model_cls(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
        segments_gen, info = model.transcribe(str(audio_path), word_timestamps=True, vad_filter=True)
        total_duration = float(getattr(info, "duration", 0.0) or 0.0)
        last_reported_pct = -2

        for seg in segments_gen:
            segments_data.append({
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "text": seg.text.strip(),
            })
            if seg.words:
                for w in seg.words:
                    word_text = w.word.strip()
                    if not word_text:
                        continue
                    words_data.append({
                        "word": word_text,
                        "start": round(w.start, 2),
                        "end": round(w.end, 2),
                    })
            if on_progress is not None and total_duration > 0:
                clamped = min(float(seg.end), total_duration)
                pct = int(clamped / total_duration * 100)
                if pct >= last_reported_pct + 2:
                    last_reported_pct = pct
                    on_progress(clamped, total_duration)

        if on_progress is not None and total_duration > 0 and last_reported_pct < 100:
            on_progress(total_duration, total_duration)
    finally:
        model = None
        gc.collect()

    atomic_write_text(
        transcript_path,
        json.dumps(segments_data, ensure_ascii=False, indent=2),
    )
    atomic_write_text(
        words_path,
        json.dumps(words_data, ensure_ascii=False, indent=2),
    )
    return transcript_path, words_path
