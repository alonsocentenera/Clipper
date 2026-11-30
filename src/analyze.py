import json
import subprocess
import urllib.request
from pathlib import Path
import numpy as np
from pydantic import BaseModel, Field
from src.config import OLLAMA_MODEL, OLLAMA_URL


class ClipCandidate(BaseModel):
    hook_phrase: str = Field(description="Frase exacta de los primeros 3 segundos que atrapa la atención")
    why_viral: str = Field(description="Razón por la que retiene hasta el final")
    viral_score: int = Field(ge=1, le=10, description="Puntuación de viralidad de 1 a 10")
    titulo: str = Field(description="Título corto e impactante (máx 6 palabras)")
    start: float = Field(description="Segundo exacto de inicio")
    end: float = Field(description="Segundo exacto de fin")


class ClipSelection(BaseModel):
    clips: list[ClipCandidate]


def _detect_audio_peaks(audio_path: Path, top_k: int = 10, window_sec: int = 5) -> set[int]:
    """Detecta los bloques de 5s con mayor energía sonora usando FFmpeg + NumPy."""
    cmd = [
        "ffmpeg", "-i", str(audio_path),
        "-ac", "1", "-ar", "8000", "-f", "s16le", "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return set()

    step = 8000 * window_sec
    energies = []
    for i in range(0, len(samples), step):
        chunk = samples[i:i + step]
        rms = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
        energies.append((i // step, rms))

    energies.sort(key=lambda x: x[1], reverse=True)
    return {idx for idx, _ in energies[:top_k]}


def _snap_to_words(start: float, end: float, words: list[dict]) -> tuple[float, float]:
    if not words:
        return start, end
    s_word = min(words, key=lambda w: abs(w["start"] - start))
    e_word = min(words, key=lambda w: abs(w["end"] - end))
    return max(0.0, s_word["start"] - 0.1), e_word["end"] + 0.15


def analyze_transcript(
    transcript_path: Path,
    words_path: Path,
    audio_path: Path,
    project_dir: Path,
    force: bool = False,
) -> Path:
    clips_path = project_dir / "clips.json"
    if clips_path.exists() and not force:
        return clips_path

    segments = json.loads(transcript_path.read_text(encoding="utf-8"))
    words = json.loads(words_path.read_text(encoding="utf-8"))
    total_sec = segments[-1]["end"] if segments else 0.0

    # Cantidad dinámica según duración
    if total_sec < 720:
        target_clips = 2
    elif total_sec < 1500:
        target_clips = 4
    else:
        target_clips = 6

    peak_windows = _detect_audio_peaks(audio_path)

    lines = []
    for seg in segments:
        tag = " [PICO DE AUDIO]" if int(seg["start"] // 5) in peak_windows else ""
        lines.append(f"[{seg['start']:.1f}-{seg['end']:.1f}]{tag} {seg['text']}")
    compact_text = "\n".join(lines)

    prompt = (
        f"Eres un editor experto de TikTok y YouTube Shorts. Analiza esta transcripción y selecciona "
        f"los {target_clips + 2} mejores momentos virales de entre 30 y 55 segundos cada uno.\n"
        f"Prioriza momentos con gancho inmediato, historia completa, polémica, humor o [PICO DE AUDIO].\n"
        f"Rellena primero hook_phrase, why_viral y viral_score antes de elegir start y end.\n\n"
        f"TRANSCRIPCIÓN:\n{compact_text}"
    )

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": ClipSelection.model_json_schema(),
        "options": {"temperature": 0.3},
    }

    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    parsed = ClipSelection.model_validate_json(data["message"]["content"])
    valid_clips = [c for c in parsed.clips if c.viral_score >= 7 and (c.end - c.start) >= 15]
    valid_clips.sort(key=lambda c: c.viral_score, reverse=True)
    valid_clips = valid_clips[:target_clips]

    final_clips = []
    for c in valid_clips:
        s, e = _snap_to_words(c.start, c.end, words)
        item = c.model_dump()
        item["start"] = round(s, 2)
        item["end"] = round(e, 2)
        final_clips.append(item)

    clips_path.write_text(json.dumps(final_clips, ensure_ascii=False, indent=2), encoding="utf-8")
    return clips_path