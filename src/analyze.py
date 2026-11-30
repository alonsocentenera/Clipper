import json
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from src.config import OLLAMA_MODEL, OLLAMA_NUM_CTX, OLLAMA_TEMPERATURE, OLLAMA_URL

# Silence gap thresholds and boundary padding constants (seconds)
_SNAP_SILENCE_START = 0.35
_SNAP_SILENCE_END = 0.40
_SNAP_WINDOW = 3.0
_PAD_LEAD = 0.25
_PAD_TAIL = 0.45
_OVERLAP_THRESHOLD = 0.30


class ClipCandidate(BaseModel):
    topic: str = Field(description="Tema concreto del que trata el clip")
    setup_context: str = Field(
        description="Premisa, pregunta o situación necesaria para entender el clip sin ver el resto"
    )
    payoff: str = Field(
        description="Remate, reacción, dato sorprendente o conclusión que cierra el clip"
    )
    is_self_contained: bool = Field(
        description="True solo si el clip tiene sentido completo sin ver el resto del video"
    )
    start_quote: str = Field(description="Primeras 4-6 palabras exactas donde empieza el setup")
    end_quote: str = Field(description="Últimas 4-6 palabras exactas donde termina el payoff")
    start: float = Field(description="Segundo de inicio del clip")
    end: float = Field(description="Segundo de fin del clip")
    viral_score: int = Field(ge=1, le=10, description="Puntuación de viralidad de 1 a 10")
    title: str = Field(description="Título corto e impactante (máx 6 palabras)")


class ClipSelection(BaseModel):
    clips: list[ClipCandidate]


def _detect_audio_peaks(audio_path: Path, top_k: int = 10, window_sec: int = 5) -> set[int]:
    """Detect the top-k 5-second windows with highest RMS energy using FFmpeg + NumPy."""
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


def _strip_punct(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text).lower()


def _anchor_quotes_to_words(
    start_quote: str,
    end_quote: str,
    start: float,
    end: float,
    words: list[dict],
    search_window: float = 15.0,
) -> tuple[float, float]:
    """Map start_quote/end_quote to word timestamps near the LLM's numeric hints.

    Searches case-insensitively with punctuation stripped. Falls back to the
    numeric timestamps when no token match is found within search_window seconds.
    """
    if not words:
        return start, end

    sq_tokens = _strip_punct(start_quote).split()
    eq_tokens = _strip_punct(end_quote).split()

    def _find_phrase(tokens: list[str], anchor: float) -> float | None:
        candidates = [
            w for w in words
            if abs(w["start"] - anchor) <= search_window
        ]
        for i, w in enumerate(candidates):
            window_words = candidates[i:i + len(tokens)]
            stripped = [_strip_punct(ww["word"]) for ww in window_words]
            if stripped == tokens:
                return w["start"]
        return None

    anchored_start = _find_phrase(sq_tokens, start) if sq_tokens else None
    anchored_end = _find_phrase(eq_tokens, end) if eq_tokens else None

    return (anchored_start if anchored_start is not None else start,
            anchored_end if anchored_end is not None else end)


_SENTENCE_END_PUNCT = frozenset(".?!")

_TIME_RANGE_RE = re.compile(
    r"^\s*(?:del?\s+|desde(?:\s+el)?\s+|from\s+)?"
    r"(?P<start>(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?)"
    r"\s*(?:al|a|hasta(?:\s+el)?|to|until|[-–—])\s*"
    r"(?P<end>(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?)"
    r"\s*$",
    re.IGNORECASE,
)


def _parse_timestamp(token: str) -> float | None:
    parts = token.split(":")
    if len(parts) == 2:
        minutes, seconds = int(parts[0]), float(parts[1])
        if seconds >= 60:
            return None
        return minutes * 60 + seconds
    if len(parts) == 3:
        hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
        if minutes >= 60 or seconds >= 60:
            return None
        return hours * 3600 + minutes * 60 + seconds
    return None


def _parse_explicit_time_range(user_prompt: str) -> tuple[float, float] | None:
    if not user_prompt:
        return None
    match = _TIME_RANGE_RE.match(user_prompt)
    if not match:
        return None
    start_sec = _parse_timestamp(match.group("start"))
    end_sec = _parse_timestamp(match.group("end"))
    if start_sec is None or end_sec is None or start_sec >= end_sec:
        return None
    return start_sec, end_sec


def _snap_to_sentence_boundary(
    start: float,
    end: float,
    words: list[dict],
) -> tuple[float, float]:
    """Snap start/end to natural pause or sentence boundaries with lead/tail padding.

    Start: walks backward up to _SNAP_WINDOW seconds looking for a silence gap
    >= _SNAP_SILENCE_START or sentence-ending punctuation on the preceding word,
    then applies _PAD_LEAD lead-in (clamped at 0.0).

    End: walks forward up to _SNAP_WINDOW seconds looking for sentence-ending
    punctuation or a silence gap >= _SNAP_SILENCE_END after a word, then applies
    _PAD_TAIL tail padding so the final syllable is never cut abruptly.
    """
    if not words:
        return max(0.0, start - _PAD_LEAD), end + _PAD_TAIL

    # --- snap start ---
    snapped_start = start
    start_candidates = [w for w in words if start - _SNAP_WINDOW <= w["start"] <= start]
    for i in range(len(start_candidates) - 1, 0, -1):
        prev = start_candidates[i - 1]
        curr = start_candidates[i]
        gap = curr["start"] - prev["end"]
        ends_sentence = prev["word"].rstrip()[-1:] in _SENTENCE_END_PUNCT if prev["word"].strip() else False
        if gap >= _SNAP_SILENCE_START or ends_sentence:
            snapped_start = curr["start"]
            break

    # --- snap end ---
    snapped_end = end
    end_candidates = [w for w in words if end <= w["end"] <= end + _SNAP_WINDOW]
    for i, w in enumerate(end_candidates):
        ends_sentence = w["word"].rstrip()[-1:] in _SENTENCE_END_PUNCT if w["word"].strip() else False
        next_gap = (
            (end_candidates[i + 1]["start"] - w["end"]) if i + 1 < len(end_candidates) else _SNAP_SILENCE_END
        )
        if ends_sentence or next_gap >= _SNAP_SILENCE_END:
            snapped_end = w["end"]
            break

    final_start = max(0.0, snapped_start - _PAD_LEAD)
    final_end = snapped_end + _PAD_TAIL
    return final_start, final_end


def _deduplicate_overlapping_clips(clips: list[dict]) -> list[dict]:
    """Remove overlapping clips, keeping the one with the higher viral_score.

    Overlap is defined as > _OVERLAP_THRESHOLD of the shorter clip's duration.
    """
    clips = sorted(clips, key=lambda c: c["viral_score"], reverse=True)
    kept: list[dict] = []
    for candidate in clips:
        overlap_found = False
        for existing in kept:
            overlap = max(0.0, min(candidate["end"], existing["end"]) - max(candidate["start"], existing["start"]))
            shorter_dur = min(candidate["end"] - candidate["start"], existing["end"] - existing["start"])
            if shorter_dur > 0 and overlap / shorter_dur > _OVERLAP_THRESHOLD:
                overlap_found = True
                break
        if not overlap_found:
            kept.append(candidate)
    return kept


def analyze_transcript(
    transcript_path: Path,
    words_path: Path,
    audio_path: Path,
    project_dir: Path,
    force: bool = False,
    user_prompt: str | None = None,
) -> Path:
    """Run LLM clip selection (or direct time-range extraction) and write clips.json."""
    clips_path = project_dir / "clips.json"
    if clips_path.exists() and not force and not user_prompt:
        return clips_path

    words = json.loads(words_path.read_text(encoding="utf-8"))

    if user_prompt:
        explicit_range = _parse_explicit_time_range(user_prompt)
        if explicit_range is not None:
            start_sec, end_sec = explicit_range
            if words:
                s, e = _snap_to_sentence_boundary(start_sec, end_sec, words)
            else:
                s, e = start_sec, end_sec
            candidate = ClipCandidate(
                topic=user_prompt.strip(),
                setup_context="Requested explicit time range",
                payoff="Requested explicit time range",
                is_self_contained=True,
                start_quote="",
                end_quote="",
                start=round(s, 2),
                end=round(e, 2),
                viral_score=10,
                title=user_prompt.strip()[:60],
            )
            clips_path.write_text(
                json.dumps([candidate.model_dump()], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return clips_path

    segments = json.loads(transcript_path.read_text(encoding="utf-8"))
    total_sec = segments[-1]["end"] if segments else 0.0

    if total_sec < 720:
        target_clips = 2
    elif total_sec < 1500:
        target_clips = 4
    else:
        target_clips = 6

    peak_windows = _detect_audio_peaks(audio_path)

    lines = []
    for seg in segments:
        # High-energy label is a soft cue; LLM is explicitly told not to pick payoffs without setup
        tag = " [Energía alta en voz/risas]" if int(seg["start"] // 5) in peak_windows else ""
        lines.append(f"[{seg['start']:.1f}-{seg['end']:.1f}]{tag} {seg['text']}")
    compact_text = "\n".join(lines)

    if user_prompt:
        prompt = (
            f"Eres un editor experto de vídeo. Analiza esta transcripción y extrae ÚNICAMENTE "
            f"el clip o los clips que cumplan exactamente con la siguiente petición del usuario:\n"
            f"PETICIÓN DEL USUARIO: \"{user_prompt}\"\n\n"
            f"REGLAS ESTRICTAS:\n"
            f"- Ignora cualquier otro momento del vídeo que no corresponda a la petición del usuario.\n"
            f"- Si la petición menciona un tema o conversación (ej. 'toda la conversación de macarrones'), "
            f"incluye el intercambio completo desde que empieza el tema hasta que termina.\n"
            f"- Si la petición indica palabras o marcas de tiempo (ej. 'desde la palabra X del segundo 4 "
            f"hasta la palabra Y del segundo 90'), respeta exactamente esos límites.\n"
            f"- Rellena topic, setup_context y payoff con la descripción del fragmento encontrado.\n"
            f"- start_quote: primeras 4-6 palabras exactas de la transcripción donde empieza el clip.\n"
            f"- end_quote: últimas 4-6 palabras exactas de la transcripción donde termina el clip.\n"
            f"- Pon is_self_contained=true si el fragmento responde a la petición.\n\n"
            f"TRANSCRIPCIÓN:\n{compact_text}"
        )
    else:
        prompt = (
            f"Eres un editor experto de TikTok y YouTube Shorts. Analiza esta transcripción y selecciona "
            f"exactamente {target_clips + 2} clips virales de entre 30 y 55 segundos cada uno.\n\n"
            f"REGLAS ESTRICTAS:\n"
            f"- Nunca selecciones groserías, gritos o risas aisladas sin el contexto completo que las provoca.\n"
            f"- La etiqueta [Energía alta en voz/risas] indica el CLÍMAX o REMATE del momento, no el inicio. "
            f"El campo 'start' debe retroceder 10-25 segundos antes para incluir la pregunta, premisa o contexto.\n"
            f"- Cada clip DEBE tener un inicio claro (setup) y un final claro (payoff) y ser comprensible "
            f"por sí solo, sin haber visto el resto del video. Si no cumple esto, pon is_self_contained=false.\n"
            f"- Rellena topic, setup_context y payoff ANTES de elegir start y end.\n"
            f"- start_quote: primeras 4-6 palabras exactas de la transcripción donde empieza el setup.\n"
            f"- end_quote: últimas 4-6 palabras exactas de la transcripción donde termina el payoff.\n\n"
            f"TRANSCRIPCIÓN:\n{compact_text}"
        )

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": ClipSelection.model_json_schema(),
        "options": {"num_ctx": OLLAMA_NUM_CTX, "temperature": OLLAMA_TEMPERATURE},
        # Release VRAM/RAM immediately so FFmpeg NVENC rendering can claim GPU memory
        "keep_alive": 0,
    }

    _MAX_ATTEMPTS = 2
    last_exc: Exception | None = None
    parsed: ClipSelection | None = None
    for _attempt in range(_MAX_ATTEMPTS):
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parsed = ClipSelection.model_validate_json(data["message"]["content"])
            break
        except (json.JSONDecodeError, ValidationError) as exc:
            last_exc = exc
    if parsed is None:
        raise ValueError(f"Ollama returned invalid JSON after {_MAX_ATTEMPTS} attempts") from last_exc
    if user_prompt:
        valid_clips = [c for c in parsed.clips if c.start < c.end]
        valid_clips.sort(key=lambda c: c.viral_score, reverse=True)
    else:
        valid_clips = [
            c for c in parsed.clips
            if c.is_self_contained and c.viral_score >= 7 and (c.end - c.start) >= 15
        ]
        valid_clips.sort(key=lambda c: c.viral_score, reverse=True)
        valid_clips = valid_clips[:target_clips]

    final_clips = []
    for c in valid_clips:
        anchored_start, anchored_end = _anchor_quotes_to_words(
            c.start_quote, c.end_quote, c.start, c.end, words
        )
        s, e = _snap_to_sentence_boundary(anchored_start, anchored_end, words)
        item = c.model_dump()
        item["start"] = round(s, 2)
        item["end"] = round(e, 2)
        final_clips.append(item)

    final_clips = _deduplicate_overlapping_clips(final_clips)

    clips_path.write_text(json.dumps(final_clips, ensure_ascii=False, indent=2), encoding="utf-8")
    return clips_path
