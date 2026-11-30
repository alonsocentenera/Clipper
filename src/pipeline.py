import argparse
import json
from src.analyze import analyze_transcript
from src.config import DEFAULT_LAYOUT
from src.download import download_media
from src.render import render_clip
from src.transcribe import transcribe_audio


def main() -> None:
    parser = argparse.ArgumentParser(description="ClipFinder1 - Generador automático de clips verticales")
    parser.add_argument("url", help="URL de YouTube")
    parser.add_argument("--layout", choices=["auto", "split", "standard"], default=DEFAULT_LAYOUT)
    parser.add_argument("--force-analyze", action="store_true", help="Fuerza re-analizar con Ollama")
    args = parser.parse_args()

    print("1/4 Descargando vídeo y audio...")
    project_dir, video_path, audio_path = download_media(args.url)

    print("2/4 Transcribiendo con Faster-Whisper...")
    transcript_path, words_path = transcribe_audio(audio_path, project_dir)

    print("3/4 Analizando mejores clips + picos de audio...")
    clips_path = analyze_transcript(
        transcript_path, words_path, audio_path, project_dir, force=args.force_analyze
    )

    clips = json.loads(clips_path.read_text(encoding="utf-8"))
    words = json.loads(words_path.read_text(encoding="utf-8"))

    clips_dir = project_dir / "clips"
    clips_dir.mkdir(exist_ok=True)

    print(f"4/4 Renderizando {len(clips)} clips (layout={args.layout})...")
    for idx, clip in enumerate(clips, start=1):
        ass_path = clips_dir / f"clip_{idx:02d}.ass"
        out_path = clips_dir / f"clip_{idx:02d}.mp4"
        print(f"  -> Clip {idx}: [{clip['start']}s - {clip['end']}s] ({clip['viral_score']}/10) {clip['titulo']}")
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