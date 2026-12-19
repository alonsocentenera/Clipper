from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
import json
from pathlib import Path
import signal
import subprocess
import sys
from typing import Any

from src.analyze import analyze_transcript, is_clips_cache_valid
from src.config import DEFAULT_LAYOUT, DEFAULT_MAX_CLIPS, DEFAULT_MIN_SCORE
from src.download import download_media, is_download_cached, write_project_metadata
from src.process import terminate_active_processes
from src.render import render_clip, subtitle_path
from src.transcribe import is_transcript_cached, transcribe_audio


@dataclass(frozen=True)
class ProgressEvent:
    """Typed pipeline progress event emitted to CLI adapters or GUI wrappers."""

    stage: str
    status: str
    percent: int
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status,
            "percent": max(0, min(100, self.percent)),
            "message": self.message,
            "data": dict(self.data),
        }


def _configure_utf8_streams() -> None:
    """Force UTF-8 on stdio so Windows pipes do not crash or emit ANSI bytes."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _emit_event(event: ProgressEvent) -> None:
    """Write a single JSON Lines ProgressEvent to stdout for GUI consumers."""
    print(json.dumps(event.to_dict(), ensure_ascii=True), flush=True)


def _emit_progress(
    stage: str,
    status: str,
    percent: int,
    message: str,
    data: dict[str, Any] | None = None,
) -> None:
    """Write a single JSON Lines progress record to stdout for GUI consumers."""
    _emit_event(ProgressEvent(stage, status, percent, message, data or {}))


def _log(message: str, json_progress: bool) -> None:
    print(message, file=sys.stderr if json_progress else sys.stdout)


def _load_only_render_artifacts(project_dir: Path) -> tuple[list, list]:
    """Load clips.json and words.json for --only-render, raising clear errors if missing."""
    clips_path = project_dir / "clips.json"
    words_path = project_dir / "words.json"

    if not clips_path.exists():
        raise FileNotFoundError(
            f"clips.json not found in {project_dir}. "
            "Run the full pipeline first to generate analysis artifacts."
        )
    if not words_path.exists():
        raise FileNotFoundError(
            f"words.json not found in {project_dir}. "
            "Run the full pipeline first to generate transcription artifacts."
        )

    clips = json.loads(clips_path.read_text(encoding="utf-8"))
    words = json.loads(words_path.read_text(encoding="utf-8"))
    return clips, words


def _cleanup_stale_outputs(directory: Path, pattern: str, keep_count: int) -> None:
    if not directory.is_dir():
        return
    for path in directory.glob(pattern):
        suffix = path.stem.removeprefix("clip_")
        if suffix.isdigit() and int(suffix) > keep_count:
            path.unlink(missing_ok=True)


def _parse_min_score(value: str) -> int:
    try:
        score = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if not 1 <= score <= 10:
        raise argparse.ArgumentTypeError("--min-score must be between 1 and 10")
    return score


def _parse_max_clips(value: str) -> int:
    try:
        limit = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if limit < 1:
        raise argparse.ArgumentTypeError("--max-clips must be at least 1")
    return limit


def _make_cli_event_handler(
    *,
    json_progress: bool,
    layout: str,
    only_render: bool,
) -> Callable[[ProgressEvent], None]:
    def _handle(event: ProgressEvent) -> None:
        if json_progress:
            _emit_event(event)
            return

        stage, status, data = event.stage, event.status, event.data
        if stage == "download" and status == "started":
            _log("1/4 Descargando vídeo y audio...", False)
        elif stage == "download" and status == "completed" and only_render:
            _log("  (--only-render: omitiendo transcripción y análisis)", False)
        elif stage == "transcribe" and status == "started":
            _log("2/4 Transcribiendo con Faster-Whisper...", False)
        elif stage == "analyze" and status == "started":
            _log("3/4 Analizando mejores clips + picos de audio...", False)
        elif stage == "render" and status == "started":
            total_clips = data.get("total_clips", 0)
            _log(f"4/4 Renderizando {total_clips} clips (layout={layout})...", False)
        elif stage == "render" and status == "progress":
            idx = data.get("current_clip", 0)
            start = data.get("start", 0)
            end = data.get("end", 0)
            title = data.get("title", "")
            _log(f"  -> Clip {idx}: [{start}s - {end}s] {title}", False)
        elif stage == "done" and status == "completed":
            clips_dir = Path(data["project_dir"]) / "clips" if "project_dir" in data else ""
            _log(f"¡Terminado! Clips guardados en: {clips_dir}", False)

    return _handle


def run_pipeline(
    source: str,
    layout: str = DEFAULT_LAYOUT,
    force_analyze: bool = False,
    prompt: str | None = None,
    only_render: bool = False,
    json_progress: bool = False,
    min_score: int = DEFAULT_MIN_SCORE,
    max_clips: int | None = DEFAULT_MAX_CLIPS,
    on_event: Callable[[ProgressEvent], None] | None = None,
) -> list[Path]:
    """Run all pipeline stages, emitting ProgressEvents and returning rendered clip paths."""
    event_handler = on_event if on_event is not None else (_emit_event if json_progress else None)

    def emit(
        stage: str,
        status: str,
        percent: int,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        if event_handler is not None:
            event_handler(ProgressEvent(stage, status, max(0, min(100, percent)), message, data or {}))

    current_stage = "download"
    try:
        emit("download", "started", 0, "Downloading video and audio")
        download_cached = is_download_cached(source, extract_audio=not only_render)
        project_dir, video_path, audio_path = download_media(
            source,
            progress_to_stderr=json_progress,
            extract_audio=not only_render,
        )
        write_project_metadata(project_dir, source=source)
        emit(
            "download",
            "completed",
            100,
            "Download completed",
            {
                "project_dir": str(project_dir),
                "project_id": project_dir.name,
                "cached": download_cached,
            },
        )

        if only_render:
            clips, words = _load_only_render_artifacts(project_dir)
        else:
            current_stage = "transcribe"
            emit("transcribe", "started", 0, "Transcribing audio")
            transcribe_was_cached = is_transcript_cached(project_dir)
            prev_transcript_mtime = (
                (project_dir / "transcript.json").stat().st_mtime_ns
                if transcribe_was_cached
                else None
            )
            transcribe_progressed = False

            def on_transcribe_progress(seconds: float, total_seconds: float) -> None:
                nonlocal transcribe_progressed
                transcribe_progressed = True
                percent = round(seconds / total_seconds * 100) if total_seconds > 0 else 0
                emit(
                    "transcribe",
                    "progress",
                    percent,
                    f"Transcribed {seconds:.0f}s/{total_seconds:.0f}s",
                    {"seconds": round(seconds, 2), "total_seconds": round(total_seconds, 2)},
                )

            transcript_path, words_path = transcribe_audio(
                audio_path,
                project_dir,
                on_progress=on_transcribe_progress if event_handler is not None else None,
            )
            transcribe_cached = (
                transcribe_was_cached
                and not transcribe_progressed
                and transcript_path.exists()
                and transcript_path.stat().st_mtime_ns == prev_transcript_mtime
            )
            emit("transcribe", "completed", 100, "Transcription completed", {"cached": transcribe_cached})

            current_stage = "analyze"
            emit("analyze", "started", 0, "Selecting clips")
            analyze_was_cached = (
                not (force_analyze or bool(prompt))
                and is_clips_cache_valid(
                    project_dir / "clips.json",
                    project_dir / "clips_meta.json",
                    min_score,
                    max_clips,
                )
            )
            prev_clips_mtime = (
                (project_dir / "clips.json").stat().st_mtime_ns
                if analyze_was_cached
                else None
            )
            analyze_progressed = False

            def on_analyze_progress(current_chunk: int, total_chunks: int) -> None:
                nonlocal analyze_progressed
                analyze_progressed = True
                percent = round(current_chunk / total_chunks * 100) if total_chunks else 0
                emit(
                    "analyze",
                    "progress",
                    percent,
                    f"Analyzed chunk {current_chunk}/{total_chunks}",
                    {"current_chunk": current_chunk, "total_chunks": total_chunks},
                )

            clips_path = analyze_transcript(
                transcript_path,
                words_path,
                audio_path,
                project_dir,
                force=force_analyze or bool(prompt),
                user_prompt=prompt,
                on_progress=on_analyze_progress if event_handler is not None else None,
                min_score=min_score,
                max_clips=max_clips,
            )
            analyze_cached = (
                analyze_was_cached
                and not analyze_progressed
                and clips_path.exists()
                and clips_path.stat().st_mtime_ns == prev_clips_mtime
            )
            emit("analyze", "completed", 100, "Clip selection completed", {"cached": analyze_cached})

            clips = json.loads(clips_path.read_text(encoding="utf-8"))
            words = json.loads(words_path.read_text(encoding="utf-8"))

        clips_dir = project_dir / "clips"
        clips_dir.mkdir(exist_ok=True)
        word_starts = [w["start"] for w in words]

        current_stage = "render"
        total_clips = len(clips)
        _cleanup_stale_outputs(clips_dir, "clip_*.mp4", total_clips)
        _cleanup_stale_outputs(project_dir / "subtitles", "clip_*.ass", total_clips)
        emit("render", "started", 0, f"Rendering {total_clips} clips", {"total_clips": total_clips})
        output_paths: list[Path] = []
        for idx, clip in enumerate(clips, start=1):
            ass_path = subtitle_path(project_dir, idx)
            out_path = clips_dir / f"clip_{idx:02d}.mp4"
            clip_title = clip.get("title") or clip.get("titulo", "")
            render_clip(
                video_path=video_path,
                ass_path=ass_path,
                output_path=out_path,
                start_sec=clip["start"],
                end_sec=clip["end"],
                words=words,
                title=clip_title,
                layout=layout,
                progress_to_stderr=json_progress,
                word_starts=word_starts,
            )
            output_paths.append(out_path)
            percent = round(idx / total_clips * 100) if total_clips else 100
            emit(
                "render",
                "progress",
                percent,
                f"Rendered clip {idx}/{total_clips}",
                {
                    "current_clip": idx,
                    "total_clips": total_clips,
                    "path": str(out_path),
                    "title": clip_title,
                    "start": clip["start"],
                    "end": clip["end"],
                },
            )
        emit("render", "completed", 100, "Rendering completed")
        write_project_metadata(project_dir, source=source)

        emit(
            "done",
            "completed",
            100,
            "Pipeline finished",
            {
                "clips": [str(p) for p in output_paths],
                "project_dir": str(project_dir),
            },
        )
        return output_paths
    except KeyboardInterrupt:
        terminate_active_processes()
        emit(current_stage, "cancelled", 0, "Pipeline cancelled", {"cancelled": True})
        raise
    except Exception as exc:
        emit(
            current_stage,
            "error",
            0,
            str(exc) or exc.__class__.__name__,
            {"error": exc.__class__.__name__},
        )
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clipper - Generador automático de clips verticales")
    parser.add_argument("source", help="URL de YouTube o ruta a un archivo de vídeo local")
    parser.add_argument("--layout", choices=["auto", "split", "standard"], default=DEFAULT_LAYOUT)
    parser.add_argument("--force-analyze", action="store_true", help="Fuerza re-analizar con Ollama")
    parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        default=None,
        help="Instrucción o rango de tiempo para extraer un clip específico (ej. '0:00 al 0:13' o 'conversación de macarrones')",
    )
    parser.add_argument(
        "--only-render",
        action="store_true",
        help="Omite descarga, transcripción y análisis; carga clips.json y words.json existentes",
    )
    parser.add_argument(
        "--min-score",
        type=_parse_min_score,
        default=DEFAULT_MIN_SCORE,
        help=f"Puntuación mínima de viralidad (1-10) para conservar un clip (por defecto: {DEFAULT_MIN_SCORE})",
    )
    parser.add_argument(
        "--max-clips",
        type=_parse_max_clips,
        default=DEFAULT_MAX_CLIPS,
        help="Límite máximo opcional de clips a renderizar (>= 1; por defecto: sin límite)",
    )
    parser.add_argument(
        "--json-progress",
        action="store_true",
        help="Emite progreso en JSON Lines por stdout para integraciones GUI",
    )
    return parser


def main() -> None:
    """CLI entry point for Clipper."""
    _configure_utf8_streams()
    args = _build_parser().parse_args()

    def _handle_signal(_signum: int, _frame: object) -> None:
        terminate_active_processes()
        raise KeyboardInterrupt

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    signal.signal(signal.SIGINT, _handle_signal)
    if prev_sigterm is not None:
        signal.signal(signal.SIGTERM, _handle_signal)

    cli_handler = _make_cli_event_handler(
        json_progress=args.json_progress,
        layout=args.layout,
        only_render=args.only_render,
    )
    try:
        run_pipeline(
            source=args.source,
            layout=args.layout,
            force_analyze=args.force_analyze,
            prompt=args.prompt,
            only_render=args.only_render,
            json_progress=args.json_progress,
            min_score=args.min_score,
            max_clips=args.max_clips,
            on_event=cli_handler,
        )
    except KeyboardInterrupt:
        print("Ejecución cancelada.", file=sys.stderr)
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


if __name__ == "__main__":
    main()
