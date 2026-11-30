import json
from pathlib import Path
from faster_whisper import WhisperModel
from src.config import WHISPER_COMPUTE_TYPE, WHISPER_DEVICE, WHISPER_MODEL


def transcribe_audio(audio_path: Path, project_dir: Path) -> tuple[Path, Path]:
    transcript_path = project_dir / "transcript.json"
    words_path = project_dir / "words.json"

    if transcript_path.exists() and words_path.exists():
        return transcript_path, words_path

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

    transcript_path.write_text(json.dumps(segments_data, ensure_ascii=False, indent=2), encoding="utf-8")
    words_path.write_text(json.dumps(words_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return transcript_path, words_path