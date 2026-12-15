import argparse
import json
import signal
import sys
from pathlib import Path

from src.analyze import analyze_transcript
from src.config import DEFAULT_LAYOUT, DEFAULT_MAX_CLIPS, DEFAULT_MIN_SCORE
from src.download import download_media
from src.process import terminate_active_processes
from src.render import _subtitle_path, render_clip
from src.transcribe import transcribe_audio


def _configure_utf8_streams() -> None:
    """Force UTF-8 on stdio so Windows pipes do not crash or emit ANSI bytes."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _emit_progress(
    stage: str,
    status: str,
    percent: int,
    message: str,
    data: dict | None = None,
) -> None:
    """Write a single JSON Lines progress record to stdout for GUI consumers."""
    payload = {
        "stage": stage,
        "status": status,
        "percent": max(0, min(100, percent)),
        "message": message,
        "data": data or {},
    }
    print(json.dumps(payload, ensure_ascii=True), flush=True)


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


def run_pipeline(
    source: str,
    layout: str = DEFAULT_LAYOUT,
    force_analyze: bool = False,
    prompt: str | None = None,
    only_render: bool = False,
    json_progress: bool = False,
    min_score: int = DEFAULT_MIN_SCORE,
    max_clips: int | None = DEFAULT_MAX_CLIPS,
) -> list[Path]:
    """Run all pipeline stages and return the rendered clip paths."""
    def emit(stage: str, status: str, percent: int, message: str, data: dict | None = None) -> None:
        if json_progress:
            _emit_progress(stage, status, percent, message, data)

    current_stage = "download"
    try:
        emit("download", "started", 0, "Downloading video and audio")
        _log("1/4 Descargando vídeo y audio...", json_progress)
        project_dir, video_path, audio_path = download_media(
            source,
            progress_to_stderr=json_progress,
            extract_audio=not only_render,
        )
        emit("download", "completed", 100, "Download completed")

        if only_render:
            _log("  (--only-render: omitiendo transcripción y análisis)", json_progress)
            clips, words = _load_only_render_artifacts(project_dir)
        else:
            current_stage = "transcribe"
            emit("transcribe", "started", 0, "Transcribing audio")
            _log("2/4 Transcribiendo con Faster-Whisper...", json_progress)

            def on_transcribe_progress(seconds: float, total_seconds: float) -> None:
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
                on_progress=on_transcribe_progress if json_progress else None,
            )
            emit("transcribe", "completed", 100, "Transcription completed")

            current_stage = "analyze"
            emit("analyze", "started", 0, "Selecting clips")
            _log("3/4 Analizando mejores clips + picos de audio...", json_progress)

            def on_analyze_progress(current_chunk: int, total_chunks: int) -> None:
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
                on_progress=on_analyze_progress if json_progress else None,
                min_score=min_score,
                max_clips=max_clips,
            )
            emit("analyze", "completed", 100, "Clip selection completed")

            clips = json.loads(clips_path.read_text(encoding="utf-8"))
            words = json.loads(words_path.read_text(encoding="utf-8"))

        clips_dir = project_dir / "clips"
        clips_dir.mkdir(exist_ok=True)

        current_stage = "render"
        total_clips = len(clips)
        _cleanup_stale_outputs(clips_dir, "clip_*.mp4", total_clips)
        _cleanup_stale_outputs(project_dir / "subtitles", "clip_*.ass", total_clips)
        emit("render", "started", 0, f"Rendering {total_clips} clips", {"total_clips": total_clips})
        _log(f"4/4 Renderizando {total_clips} clips (layout={layout})...", json_progress)
        output_paths: list[Path] = []
        for idx, clip in enumerate(clips, start=1):
            ass_path = _subtitle_path(project_dir, idx)
            out_path = clips_dir / f"clip_{idx:02d}.mp4"
            clip_title = clip.get("title") or clip.get("titulo", "")
            _log(
                f"  -> Clip {idx}: [{clip['start']}s - {clip['end']}s] "
                f"({clip['viral_score']}/10) {clip_title}",
                json_progress,
            )
            render_clip(
                video_path=video_path,
                ass_path=ass_path,
                output_path=out_path,
                start_sec=clip["start"],
                end_sec=clip["end"],
                words=words,
                titulo=clip_title,
                layout=layout,
                progress_to_stderr=json_progress,
            )
            output_paths.append(out_path)
            percent = round(idx / total_clips * 100) if total_clips else 100
            emit(
                "render",
                "progress",
                percent,
                f"Rendered clip {idx}/{total_clips}",
                {"current_clip": idx, "total_clips": total_clips},
            )
        emit("render", "completed", 100, "Rendering completed")

        _log(f"¡Terminado! Clips guardados en: {clips_dir}", json_progress)
        emit("done", "completed", 100, "Pipeline finished", {"clips": [str(p) for p in output_paths]})
        return output_paths
    except KeyboardInterrupt:
        terminate_active_processes()
        emit(current_stage, "cancelled", 0, "Pipeline cancelled", {"cancelled": True})
        raise
    except Exception as exc:
        if json_progress:
            _emit_progress(
                current_stage,
                "error",
                0,
                str(exc) or exc.__class__.__name__,
                {"error": exc.__class__.__name__},
            )
        raise


def main() -> None:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(description="ClipFinder1 - Generador automático de clips verticales")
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
        type=int,
        default=DEFAULT_MIN_SCORE,
        help=f"Puntuación mínima de viralidad (1-10) para conservar un clip (por defecto: {DEFAULT_MIN_SCORE})",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=DEFAULT_MAX_CLIPS,
        help="Límite máximo opcional de clips a renderizar (por defecto: sin límite)",
    )
    parser.add_argument(
        "--json-progress",
        action="store_true",
        help="Emite progreso en JSON Lines por stdout para integraciones GUI",
    )
    args = parser.parse_args()

    def _handle_signal(_signum: int, _frame: object) -> None:
        terminate_active_processes()
        raise KeyboardInterrupt

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    signal.signal(signal.SIGINT, _handle_signal)
    if prev_sigterm is not None:
        signal.signal(signal.SIGTERM, _handle_signal)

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
        )
    except KeyboardInterrupt:
        _log("Ejecución cancelada.", args.json_progress)
        sys.exit(130)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


if __name__ == "__main__":
    main()