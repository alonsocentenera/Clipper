import argparse
import json
from pathlib import Path

from src.analyze import analyze_transcript
from src.config import DEFAULT_LAYOUT
from src.download import download_media
from src.render import _subtitle_path, render_clip
from src.transcribe import transcribe_audio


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


def main() -> None:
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
    args = parser.parse_args()

    print("1/4 Descargando vídeo y audio...")
    project_dir, video_path, _ = download_media(args.source)

    if args.only_render:
        print("  (--only-render: omitiendo transcripción y análisis)")
        clips, words = _load_only_render_artifacts(project_dir)
    else:
        audio_path = project_dir / "audio.m4a"

        print("2/4 Transcribiendo con Faster-Whisper...")
        transcript_path, words_path = transcribe_audio(audio_path, project_dir)

        print("3/4 Analizando mejores clips + picos de audio...")
        clips_path = analyze_transcript(
            transcript_path,
            words_path,
            audio_path,
            project_dir,
            force=args.force_analyze or bool(args.prompt),
            user_prompt=args.prompt,
        )

        clips = json.loads(clips_path.read_text(encoding="utf-8"))
        words = json.loads(words_path.read_text(encoding="utf-8"))

    clips_dir = project_dir / "clips"
    clips_dir.mkdir(exist_ok=True)

    print(f"4/4 Renderizando {len(clips)} clips (layout={args.layout})...")
    for idx, clip in enumerate(clips, start=1):
        ass_path = _subtitle_path(project_dir, idx)
        out_path = clips_dir / f"clip_{idx:02d}.mp4"
        print(f"  -> Clip {idx}: [{clip['start']}s - {clip['end']}s] ({clip['viral_score']}/10) {clip.get('titulo', '')}")
        render_clip(
            video_path=video_path,
            ass_path=ass_path,
            output_path=out_path,
            start_sec=clip["start"],
            end_sec=clip["end"],
            words=words,
            titulo=clip.get("titulo", ""),
            layout=args.layout,
        )

    print(f"¡Terminado! Clips guardados en: {clips_dir}")


if __name__ == "__main__":
    main()