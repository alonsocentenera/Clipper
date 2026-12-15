import json
import os
import site
import sys
from pathlib import Path
from faster_whisper import WhisperModel
from src.config import WHISPER_COMPUTE_TYPE, WHISPER_DEVICE, WHISPER_MODEL
from src.process import atomic_write_text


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


def transcribe_audio(audio_path: Path, project_dir: Path) -> tuple[Path, Path]:
    transcript_path = project_dir / "transcript.json"
    words_path = project_dir / "words.json"

    if (
        transcript_path.exists()
        and words_path.exists()
        and transcript_path.stat().st_size > 0
        and words_path.stat().st_size > 0
    ):
        return transcript_path, words_path

    _register_windows_cuda_dlls()
    model = WhisperModel(
        WHISPER_MODEL,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
    )
    segments_gen, _ = model.transcribe(str(audio_path), word_timestamps=True, vad_filter=True)

    segments_data = []
    words_data = []

    for seg in segments_gen:
        segments_data.append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": seg.text.strip(),
        })
        if seg.words:
            for w in seg.words:
                words_data.append({
                    "word": w.word.strip(),
                    "start": round(w.start, 2),
                    "end": round(w.end, 2),
                })

    atomic_write_text(
        transcript_path,
        json.dumps(segments_data, ensure_ascii=False, indent=2),
    )
    atomic_write_text(
        words_path,
        json.dumps(words_data, ensure_ascii=False, indent=2),
    )
    return transcript_path, words_path