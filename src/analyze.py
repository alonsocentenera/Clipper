from bisect import bisect_left, bisect_right
from collections.abc import Callable
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from src.config import (
    DEFAULT_MAX_CLIPS,
    DEFAULT_MIN_SCORE,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_TEMPERATURE,
    OLLAMA_URL,
)
from src.process import atomic_write_text, register_process, terminate_active_processes, unregister_process

# Silence gap thresholds and boundary padding constants (seconds)
_SNAP_SILENCE_START = 0.35
_SNAP_SILENCE_END = 0.40
_SNAP_WINDOW = 3.0
_PAD_LEAD = 0.25
_PAD_TAIL = 0.45
_OVERLAP_THRESHOLD = 0.30

# Long transcripts are split so prompt + JSON reply fit inside num_ctx=8192.
# Spanish transcripts tokenize poorly, so 9000 chars is the safe ceiling.
_CHUNK_TARGET_SEC = 600.0
_CHUNK_TARGET_CHARS = 9000
_CHUNK_OVERLAP_SEC = 120.0
_CHUNK_CUT_SEARCH_SEGMENTS = 10
# Guided and auto modes must not yield multi-minute hallucinated clips.
_MIN_AUTO_CLIP_SEC = 15.0
_SAFETY_MAX_CLIP_SEC = 120.0
_BOUNDARY_DEDUP_PENALTY = 1.5
_BOUNDARY_EPS = 1.0
_MAX_ATTEMPTS = 2
# Asking a chunk for the full-video target bloats the JSON beyond num_ctx.
_MULTI_CHUNK_MAX_CLIPS = 3
_OLLAMA_NUM_PREDICT = 2048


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


def _detect_audio_peaks(
    audio_path: Path,
    top_k: int | None = None,
    window_sec: int = 5,
) -> set[int]:
    """Detect high-RMS audio windows in O(1) RAM by streaming FFmpeg PCM blocks."""
    cmd = [
        "ffmpeg", "-i", str(audio_path),
        "-ac", "1", "-ar", "8000", "-f", "s16le", "-",
    ]
    block_bytes = 8000 * window_sec * 2
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    register_process(proc)
    energies: list[tuple[int, float]] = []
    try:
        if proc.stdout is None:
            raise RuntimeError("FFmpeg stdout pipe is unavailable")
        idx = 0
        buf = bytearray()
        while True:
            chunk = proc.stdout.read(block_bytes - len(buf))
            if chunk:
                buf.extend(chunk)
            if len(buf) >= block_bytes or (not chunk and buf):
                usable = len(buf) - (len(buf) % 2)
                if usable > 0:
                    samples = np.frombuffer(buf[:usable], dtype=np.int16).astype(np.float32)
                    rms = float(np.sqrt(np.mean(samples ** 2)))
                    energies.append((idx, rms))
                idx += 1
                buf.clear()
            if not chunk:
                break
        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
    except KeyboardInterrupt:
        terminate_active_processes()
        raise
    finally:
        unregister_process(proc)

    if not energies:
        return set()
    effective_k = top_k if top_k is not None else max(10, len(energies) // 30)
    energies.sort(key=lambda x: x[1], reverse=True)
    return {win_idx for win_idx, _ in energies[:effective_k]}


def _strip_punct(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text).lower()


def _anchor_quotes_to_words(
    start_quote: str,
    end_quote: str,
    start: float,
    end: float,
    words: list[dict],
    search_window: float = 15.0,
    word_starts: list[float] | None = None,
) -> tuple[float, float]:
    """Map start_quote/end_quote to word timestamps near the LLM's numeric hints.

    Searches case-insensitively with punctuation stripped. Returns the first
    word's start for start_quote and the last word's end for end_quote, picking
    the match closest to the anchor timestamp. Falls back to numeric timestamps
    when no match is found or when anchored bounds would invert.
    """
    if not words:
        return start, end

    starts = word_starts if word_starts is not None else [w["start"] for w in words]
    sq_tokens = [t for t in _strip_punct(start_quote).split() if t]
    eq_tokens = [t for t in _strip_punct(end_quote).split() if t]

    def _find_phrase(tokens: list[str], anchor: float, edge: str) -> float | None:
        if edge == "start":
            lo = bisect_left(starts, anchor - search_window)
            hi = bisect_right(starts, anchor + search_window)
            candidates = words[lo:hi]
        else:
            # Pad lookback by 10s so words starting before the window but ending inside it are included.
            lo = bisect_left(starts, anchor - search_window - 10.0)
            hi = bisect_right(starts, anchor + search_window)
            candidates = [w for w in words[lo:hi] if abs(w["end"] - anchor) <= search_window]

        best_ts: float | None = None
        best_dist = float("inf")
        for i in range(len(candidates) - len(tokens) + 1):
            window_words = candidates[i:i + len(tokens)]
            stripped = [_strip_punct(ww["word"]).strip() for ww in window_words]
            if stripped == tokens:
                ts = window_words[0]["start"] if edge == "start" else window_words[-1]["end"]
                dist = abs(ts - anchor)
                if dist < best_dist:
                    best_dist = dist
                    best_ts = ts
        return best_ts

    anchored_start = _find_phrase(sq_tokens, start, "start") if sq_tokens else None
    anchored_end = _find_phrase(eq_tokens, end, "end") if eq_tokens else None

    final_start = anchored_start if anchored_start is not None else start
    final_end = anchored_end if anchored_end is not None else end
    if final_start >= final_end:
        return start, end
    return final_start, final_end


_SENTENCE_END_PUNCT = frozenset(".?!")

_TIME_RANGE_RE = re.compile(
    r"^\s*(?:del?\s+|desde(?:\s+el)?\s+|from\s+)?"
    r"(?P<start>(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?)"
    r"\s*(?:al|a|hasta(?:\s+el)?|to|until|[-–—])\s*"
    r"(?P<end>(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?)"
    r"\s*$",
    re.IGNORECASE,
)

# Unanchored variant used to detect ranges embedded in a longer prompt.
_TIME_RANGE_SEARCH_RE = re.compile(
    r"(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?"
    r"\s*(?:al|a|hasta(?:\s+el)?|to|until|[-–—])\s*"
    r"(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?",
    re.IGNORECASE,
)

_CLIP_LIMIT_RE = re.compile(r"\b(\d{1,2})\s+clips?\b", re.IGNORECASE)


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


def _prompt_has_explicit_time_range(user_prompt: str | None) -> bool:
    return bool(user_prompt and _TIME_RANGE_SEARCH_RE.search(user_prompt))


def _parse_requested_clip_limit(user_prompt: str | None) -> int | None:
    if not user_prompt:
        return None
    match = _CLIP_LIMIT_RE.search(user_prompt)
    if not match:
        return None
    limit = int(match.group(1))
    return limit if limit > 0 else None


_PEAK_TAG = " [Energía alta en voz/risas]"
_PEAK_TAG_LEN = len(_PEAK_TAG)


def _segment_format_length(segment: dict, has_peak: bool = False) -> int:
    extra = _PEAK_TAG_LEN if has_peak else 0
    return len(f"[{segment['start']:.1f}-{segment['end']:.1f}] {segment['text']}") + extra + 1


def _pick_chunk_cut(segments: list[dict], start_idx: int, target_idx: int) -> int:
    low = max(start_idx + 1, target_idx - _CHUNK_CUT_SEARCH_SEGMENTS)
    best_idx = target_idx
    best_gap = float("-inf")
    for idx in range(low, target_idx + 1):
        if idx + 1 >= len(segments):
            break
        gap = segments[idx + 1]["start"] - segments[idx]["end"]
        if gap > best_gap or (gap == best_gap and idx > best_idx):
            best_gap = gap
            best_idx = idx
    return best_idx


def _chunk_transcript(
    segments: list[dict],
    target_sec: float = _CHUNK_TARGET_SEC,
    target_chars: int = _CHUNK_TARGET_CHARS,
    overlap_sec: float = _CHUNK_OVERLAP_SEC,
    peak_windows: set[int] | None = None,
) -> list[list[dict]]:
    """Split segments into overlapping chunks, cutting only at segment boundaries."""
    if not segments:
        return []

    def _seg_len(seg: dict) -> int:
        has_peak = bool(peak_windows and int(seg["start"] // 5) in peak_windows)
        return _segment_format_length(seg, has_peak=has_peak)

    total_sec = segments[-1]["end"] - segments[0]["start"]
    total_chars = sum(_seg_len(seg) for seg in segments)
    if total_sec <= target_sec and total_chars <= target_chars:
        return [list(segments)]

    chunks: list[list[dict]] = []
    start_idx = 0
    total = len(segments)
    while start_idx < total:
        chunk_start = segments[start_idx]["start"]
        chars = 0
        target_idx = total - 1
        for idx in range(start_idx, total):
            chars += _seg_len(segments[idx])
            if segments[idx]["end"] - chunk_start >= target_sec or chars >= target_chars:
                target_idx = idx
                break

        if target_idx >= total - 1:
            chunks.append(segments[start_idx:])
            break

        cut_idx = _pick_chunk_cut(segments, start_idx, target_idx)
        chunks.append(segments[start_idx:cut_idx + 1])

        cut_end_time = segments[cut_idx]["end"]
        # Guarantee at least 50% forward stride so dense transcripts do not stall.
        min_next_start = start_idx + max(1, (cut_idx - start_idx + 1) // 2)
        next_start = cut_idx
        while (
            next_start - 1 >= min_next_start
            and segments[next_start - 1]["start"] >= cut_end_time - overlap_sec
        ):
            next_start -= 1
        if next_start < min_next_start:
            next_start = min_next_start
        start_idx = next_start

    return chunks


def _snap_to_sentence_boundary(
    start: float,
    end: float,
    words: list[dict],
    word_starts: list[float] | None = None,
    word_ends: list[float] | None = None,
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

    starts = word_starts if word_starts is not None else [w["start"] for w in words]
    ends = word_ends if word_ends is not None else [w["end"] for w in words]

    # --- snap start ---
    snapped_start = start
    s_lo = bisect_left(starts, start - _SNAP_WINDOW)
    s_hi = bisect_right(starts, start)
    for i in range(s_hi - 1, s_lo, -1):
        prev = words[i - 1]
        curr = words[i]
        gap = curr["start"] - prev["end"]
        ends_sentence = prev["word"].rstrip()[-1:] in _SENTENCE_END_PUNCT if prev["word"].strip() else False
        if gap >= _SNAP_SILENCE_START or ends_sentence:
            snapped_start = curr["start"]
            break

    # --- snap end ---
    snapped_end = end
    e_lo = bisect_left(ends, end)
    e_hi = bisect_right(ends, end + _SNAP_WINDOW)
    for i in range(e_lo, e_hi):
        w = words[i]
        ends_sentence = w["word"].rstrip()[-1:] in _SENTENCE_END_PUNCT if w["word"].strip() else False
        next_gap = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else _SNAP_SILENCE_END
        if ends_sentence or next_gap >= _SNAP_SILENCE_END:
            snapped_end = w["end"]
            break

    final_start = max(0.0, snapped_start - _PAD_LEAD)
    final_end = snapped_end + _PAD_TAIL
    return final_start, final_end


def _dedup_priority(clip: dict) -> tuple[float, bool, float]:
    # Subtract 1.5 from integer viral_score so an interior clip beats a boundary-truncated
    # duplicate whenever they are within 1 score point, while a >=2-point advantage still wins.
    touches_boundary = bool(clip.get("_touches_boundary", False))
    effective_score = float(clip["viral_score"]) - (_BOUNDARY_DEDUP_PENALTY if touches_boundary else 0.0)
    return (-effective_score, touches_boundary, float(clip["start"]))


def _deduplicate_overlapping_clips(clips: list[dict]) -> list[dict]:
    """Remove overlapping clips, preferring higher score and interior over boundary clips.

    Overlap is defined as > _OVERLAP_THRESHOLD of the shorter clip's duration.
    Complete interior clips beat boundary-truncated clips within 1 viral_score point.
    """
    clips = sorted(clips, key=_dedup_priority)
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


def _format_chunk_text(segments: list[dict], peak_windows: set[int]) -> str:
    lines = []
    for seg in segments:
        # High-energy label is a soft cue; LLM is explicitly told not to pick payoffs without setup
        tag = _PEAK_TAG if int(seg["start"] // 5) in peak_windows else ""
        lines.append(f"[{seg['start']:.1f}-{seg['end']:.1f}]{tag} {seg['text']}")
    return "\n".join(lines)


def _build_analysis_prompt(
    compact_text: str,
    user_prompt: str | None,
    max_clips_per_chunk: int,
    allow_long_clip: bool,
) -> str:
    if user_prompt:
        duration_rule = (
            ""
            if allow_long_clip
            else f"- Sin un rango temporal explícito, cada clip debe durar como máximo "
                 f"{int(_SAFETY_MAX_CLIP_SEC)} segundos.\n"
        )
        return (
            f"Eres un editor experto de vídeo. Analiza esta transcripción y extrae ÚNICAMENTE "
            f"el clip o los clips que cumplan exactamente con la siguiente petición del usuario:\n"
            f"PETICIÓN DEL USUARIO: \"{user_prompt}\"\n\n"
            f"REGLAS ESTRICTAS:\n"
            f"- Ignora cualquier otro momento del vídeo que no corresponda a la petición del usuario.\n"
            f"- Si ningún fragmento de esta transcripción corresponde a la petición, devuelve una lista vacía [].\n"
            f"- Si la petición menciona un tema o conversación (ej. 'toda la conversación de macarrones'), "
            f"incluye el intercambio completo desde que empieza el tema hasta que termina.\n"
            f"- Si la petición indica palabras o marcas de tiempo (ej. 'desde la palabra X del segundo 4 "
            f"hasta la palabra Y del segundo 90'), respeta exactamente esos límites.\n"
            f"{duration_rule}"
            f"- Rellena topic, setup_context y payoff con la descripción del fragmento encontrado.\n"
            f"- Sé breve: topic, setup_context y payoff en una sola frase corta cada uno.\n"
            f"- start_quote: primeras 4-6 palabras exactas de la transcripción donde empieza el clip.\n"
            f"- end_quote: últimas 4-6 palabras exactas de la transcripción donde termina el clip.\n"
            f"- Pon is_self_contained=true si el fragmento responde a la petición.\n\n"
            f"TRANSCRIPCIÓN:\n{compact_text}"
        )

    return (
        f"Eres un editor experto de TikTok y YouTube Shorts. Analiza esta transcripción y selecciona "
        f"hasta {max_clips_per_chunk} clips virales de entre 30 y 55 segundos cada uno, SOLO si son "
        f"momentos genuinamente potentes, autoconclusivos y de alta retención.\n\n"
        f"REGLAS ESTRICTAS:\n"
        f"- Si este fragmento no tiene ningún momento genuinamente fuerte, autoconclusivo y de alta "
        f"retención, devuelve una lista vacía [] (clips: []). NO fuerces ni inventes clips de relleno "
        f"o flojos para alcanzar una cuota.\n"
        f"- Nunca selecciones groserías, gritos o risas aisladas sin el contexto completo que las provoca.\n"
        f"- La etiqueta [Energía alta en voz/risas] indica el CLÍMAX o REMATE del momento, no el inicio. "
        f"El campo 'start' debe retroceder 10-25 segundos antes para incluir la pregunta, premisa o contexto.\n"
        f"- Cada clip DEBE tener un inicio claro (setup) y un final claro (payoff) y ser comprensible "
        f"por sí solo, sin haber visto el resto del video. Si no cumple esto, pon is_self_contained=false.\n"
        f"- Rellena topic, setup_context y payoff ANTES de elegir start y end.\n"
        f"- Sé breve: topic, setup_context, payoff y title en una sola frase corta cada uno.\n"
        f"- start_quote: primeras 4-6 palabras exactas de la transcripción donde empieza el setup.\n"
        f"- end_quote: últimas 4-6 palabras exactas de la transcripción donde termina el payoff.\n\n"
        f"TRANSCRIPCIÓN:\n{compact_text}"
    )


def _unload_ollama_model() -> None:
    payload = {"model": OLLAMA_MODEL, "messages": [], "keep_alive": 0}
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception:
        pass


def _query_ollama(prompt: str, keep_alive: int | str = "5m") -> ClipSelection:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "format": ClipSelection.model_json_schema(),
        "options": {
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": _OLLAMA_NUM_PREDICT,
            "temperature": OLLAMA_TEMPERATURE,
        },
        "keep_alive": keep_alive,
    }

    last_exc: Exception | None = None
    last_content = ""
    for attempt in range(_MAX_ATTEMPTS):
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            message = data.get("message") if isinstance(data, dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str):
                raise ValueError("Missing string 'message.content' in Ollama response")
            last_content = content
            return ClipSelection.model_validate_json(last_content)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if exc.code == 404:
                raise RuntimeError(
                    f"Ollama model '{OLLAMA_MODEL}' not found at {OLLAMA_URL}: {err_body}"
                ) from exc
            last_exc = exc
            if attempt + 1 < _MAX_ATTEMPTS:
                time.sleep(1.0)
                continue
            raise ConnectionError(
                f"Ollama HTTP {exc.code} at {OLLAMA_URL}: {err_body}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < _MAX_ATTEMPTS:
                time.sleep(1.0)
                continue
            raise ConnectionError(
                f"Failed to reach Ollama at {OLLAMA_URL} after {_MAX_ATTEMPTS} attempts: {exc}"
            ) from exc
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_exc = exc

    exc_summary = f"{type(last_exc).__name__}: {last_exc}" if last_exc else "no exception captured"
    first = last_content[:200]
    last = last_content[-200:]
    raise ValueError(
        f"Ollama returned invalid JSON after {_MAX_ATTEMPTS} attempts "
        f"({exc_summary}). Raw response first 200 chars: {first!r} | "
        f"last 200 chars: {last!r}"
    ) from last_exc


def is_clips_cache_valid(
    clips_path: Path,
    meta_path: Path,
    min_score: int,
    max_clips: int | None,
) -> bool:
    """Return True when cached clips.json matches the requested auto-mode parameters."""
    if not (clips_path.exists() and clips_path.stat().st_size > 0):
        return False
    if not meta_path.exists():
        return True
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        meta.get("user_prompt") is None
        and meta.get("min_score") == min_score
        and meta.get("max_clips") == max_clips
        and meta.get("model") == OLLAMA_MODEL
    )


def _filter_candidates(
    candidates: list[dict],
    *,
    user_prompt: str | None,
    min_score: int,
) -> list[dict]:
    if user_prompt:
        return [c for c in candidates if c["start"] < c["end"]]
    return [
        c for c in candidates
        if c["is_self_contained"]
        and c["viral_score"] >= min_score
        and c["start"] < c["end"]
    ]


def _write_clips_artifacts(
    clips_path: Path,
    meta_path: Path,
    clips: list[dict],
    *,
    min_score: int,
    max_clips: int | None,
    user_prompt: str | None,
) -> None:
    atomic_write_text(clips_path, json.dumps(clips, ensure_ascii=False, indent=2))
    meta = {
        "min_score": min_score,
        "max_clips": max_clips,
        "user_prompt": user_prompt,
        "model": OLLAMA_MODEL,
    }
    atomic_write_text(meta_path, json.dumps(meta, ensure_ascii=False, indent=2))


def analyze_transcript(
    transcript_path: Path,
    words_path: Path,
    audio_path: Path,
    project_dir: Path,
    force: bool = False,
    user_prompt: str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    min_score: int = DEFAULT_MIN_SCORE,
    max_clips: int | None = DEFAULT_MAX_CLIPS,
) -> Path:
    """Run LLM clip selection (or direct time-range extraction) and write clips.json."""
    clips_path = project_dir / "clips.json"
    meta_path = project_dir / "clips_meta.json"
    if not force and not user_prompt and is_clips_cache_valid(
        clips_path, meta_path, min_score, max_clips
    ):
        return clips_path

    words = json.loads(words_path.read_text(encoding="utf-8"))
    word_starts = [w["start"] for w in words]
    word_ends = [w["end"] for w in words]

    if user_prompt:
        explicit_range = _parse_explicit_time_range(user_prompt)
        if explicit_range is not None:
            start_sec, end_sec = explicit_range
            if words:
                s, e = _snap_to_sentence_boundary(
                    start_sec,
                    end_sec,
                    words,
                    word_starts=word_starts,
                    word_ends=word_ends,
                )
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
            _write_clips_artifacts(
                clips_path,
                meta_path,
                [candidate.model_dump()],
                min_score=min_score,
                max_clips=max_clips,
                user_prompt=user_prompt,
            )
            return clips_path

    segments = json.loads(transcript_path.read_text(encoding="utf-8"))
    if not segments:
        _write_clips_artifacts(
            clips_path,
            meta_path,
            [],
            min_score=min_score,
            max_clips=max_clips,
            user_prompt=user_prompt,
        )
        return clips_path

    peak_windows = set() if user_prompt else _detect_audio_peaks(audio_path)
    allow_long_clip = bool(user_prompt and _prompt_has_explicit_time_range(user_prompt))

    chunks = _chunk_transcript(
        segments,
        target_sec=_CHUNK_TARGET_SEC,
        target_chars=_CHUNK_TARGET_CHARS,
        overlap_sec=_CHUNK_OVERLAP_SEC,
        peak_windows=peak_windows,
    )

    all_candidates: list[dict] = []
    total_chunks = len(chunks)
    # Keep per-chunk requests bounded so the JSON reply stays inside num_predict.
    per_chunk_limit = (
        max(1, min(max_clips, _MULTI_CHUNK_MAX_CLIPS))
        if max_clips is not None
        else _MULTI_CHUNK_MAX_CLIPS
    )
    failed_chunks = 0
    model_kept_alive = False
    try:
        for chunk_idx, chunk in enumerate(chunks):
            compact_text = _format_chunk_text(chunk, peak_windows)
            prompt = _build_analysis_prompt(compact_text, user_prompt, per_chunk_limit, allow_long_clip)
            keep_alive: int | str = 0 if chunk_idx == total_chunks - 1 else "5m"
            if keep_alive != 0:
                model_kept_alive = True
            try:
                parsed = _query_ollama(prompt, keep_alive=keep_alive)
                if keep_alive == 0:
                    model_kept_alive = False
            except ValueError as exc:
                if keep_alive == 0:
                    model_kept_alive = False
                failed_chunks += 1
                print(
                    f"Warning: chunk {chunk_idx + 1}/{total_chunks} skipped after invalid JSON: {exc}",
                    file=sys.stderr,
                )
                parsed = None

            if on_progress is not None:
                on_progress(chunk_idx + 1, total_chunks)

            if parsed is None:
                continue

            chunk_start = chunk[0]["start"]
            chunk_end = chunk[-1]["end"]
            is_first = chunk_idx == 0
            is_last = chunk_idx == len(chunks) - 1
            for clip in parsed.clips:
                item = clip.model_dump()
                item["_touches_boundary"] = (
                    (not is_first and item["start"] <= chunk_start + _BOUNDARY_EPS)
                    or (not is_last and item["end"] >= chunk_end - _BOUNDARY_EPS)
                )
                all_candidates.append(item)
    finally:
        if model_kept_alive:
            _unload_ollama_model()

    if chunks and failed_chunks == total_chunks:
        raise ValueError(f"Ollama returned invalid JSON for all {total_chunks} chunk(s)")

    valid_clips = _filter_candidates(all_candidates, user_prompt=user_prompt, min_score=min_score)

    final_clips = []
    for c in valid_clips:
        anchored_start, anchored_end = _anchor_quotes_to_words(
            c["start_quote"],
            c["end_quote"],
            c["start"],
            c["end"],
            words,
            word_starts=word_starts,
        )
        s, e = _snap_to_sentence_boundary(
            anchored_start,
            anchored_end,
            words,
            word_starts=word_starts,
            word_ends=word_ends,
        )
        if s >= e:
            continue
        c["start"] = round(s, 2)
        c["end"] = round(e, 2)
        final_clips.append(c)

    if not user_prompt:
        final_clips = [
            c for c in final_clips
            if _MIN_AUTO_CLIP_SEC <= (c["end"] - c["start"]) <= _SAFETY_MAX_CLIP_SEC
        ]
    elif not allow_long_clip:
        final_clips = [
            c for c in final_clips
            if (c["end"] - c["start"]) <= _SAFETY_MAX_CLIP_SEC
        ]

    final_clips = _deduplicate_overlapping_clips(final_clips)
    final_clips.sort(key=lambda c: (-c["viral_score"], c["start"]))

    if user_prompt:
        requested_limit = _parse_requested_clip_limit(user_prompt)
        effective_limit = requested_limit if requested_limit is not None else max_clips
        if effective_limit is not None:
            final_clips = final_clips[:effective_limit]
    elif max_clips is not None:
        final_clips = final_clips[:max_clips]

    for clip in final_clips:
        clip.pop("_touches_boundary", None)

    _write_clips_artifacts(
        clips_path,
        meta_path,
        final_clips,
        min_score=min_score,
        max_clips=max_clips,
        user_prompt=user_prompt,
    )
    return clips_path
