import os
from pathlib import Path
import sys

from src.config import (
    AUDIO_LOUDNORM,
    DEFAULT_LAYOUT,
    NVENC_CODEC,
    NVENC_CQ,
    NVENC_PRESET,
    OUT_HEIGHT,
    OUT_WIDTH,
    SPLIT_BOTTOM_HEIGHT,
    SPLIT_TOP_HEIGHT,
)
from src.process import atomic_write_text, run_cancellable
from src.vision import WebcamBox, detect_streamer_webcam


MIN_SUBTITLE_DURATION = 0.15


def _subtitle_path(project_dir: Path, clip_index: int) -> Path:
    return project_dir / "subtitles" / f"clip_{clip_index:02d}.ass"


def _meets_min_duration(start: float, end: float) -> bool:
    return end - start >= MIN_SUBTITLE_DURATION - 1e-9


def _fmt_ass_time(sec: float) -> str:
    centis = int(round(max(0.0, sec) * 100))
    h, rem = divmod(centis, 360_000)
    m, rem = divmod(rem, 6_000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    cleaned = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    # Break ASS backslash sequences (\N, \n, \h) and override braces ({...})
    return cleaned.replace("\\", "\\\u200b").replace("{", "(").replace("}", ")")


def _build_ass(
    words: list[dict],
    start_sec: float,
    end_sec: float,
    ass_path: Path,
    titulo: str = "",
    margin_v: int = 340,
) -> None:
    clip_duration = max(0.0, end_sec - start_sec)
    clip_words = [w for w in words if w["end"] > start_sec and w["start"] < end_sec]

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_WIDTH}
PlayResY: {OUT_HEIGHT}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial Black,78,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,8,4,2,60,60,{margin_v},1
Style: HookTitle,Arial Black,62,&H00FFFFFF,&H0000FFFF,&H00000000,&HB0000000,-1,0,0,0,100,100,0,0,3,12,0,8,80,80,140,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    if titulo:
        hook_end = min(3.2, clip_duration)
        if _meets_min_duration(0.0, hook_end):
            events.append(
                f"Dialogue: 1,0:00:00.00,{_fmt_ass_time(hook_end)},HookTitle,,0,0,0,,{_escape_ass_text(titulo.upper())}"
            )

    # Agrupamos de 3 en 3 palabras resaltando la palabra activa en amarillo eléctrico
    chunk_size = 3
    for i in range(0, len(clip_words), chunk_size):
        group = clip_words[i:i + chunk_size]
        for idx, active in enumerate(group):
            w_start = max(0.0, active["start"] - start_sec)
            w_end = min(clip_duration, active["end"] - start_sec)
            if not _meets_min_duration(w_start, w_end):
                continue
            parts = []
            for j, item in enumerate(group):
                txt = _escape_ass_text(item["word"].upper())
                if j == idx:
                    parts.append(r"{\c&H0000FFFF&\fscx115\fscy115}" + txt + r"{\c&H00FFFFFF&\fscx100\fscy100}")
                else:
                    parts.append(txt)
            line = " ".join(parts)
            events.append(f"Dialogue: 0,{_fmt_ass_time(w_start)},{_fmt_ass_time(w_end)},Default,,0,0,0,,{line}")

    atomic_write_text(ass_path, header + "\n".join(events) + "\n")


def _escape_ass_path(ass_path: Path) -> str:
    return (
        str(ass_path.resolve())
        .replace("\\", "/")
        .replace(":", "\\:")
        .replace("'", r"'\\\''")
    )


def _build_filter_complex(ass_path: Path, webcam_box: WebcamBox | None) -> str:
    ass_escaped = _escape_ass_path(ass_path)
    if webcam_box is not None:
        return (
            f"[0:v]crop={webcam_box.w}:{webcam_box.h}:{webcam_box.x}:{webcam_box.y},"
            f"scale={OUT_WIDTH}:{SPLIT_TOP_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={OUT_WIDTH}:{SPLIT_TOP_HEIGHT}[cam];"
            f"[0:v]crop=min(iw\\,ih*9/8):ih:(iw-min(iw\\,ih*9/8))/2:0,"
            f"scale={OUT_WIDTH}:{SPLIT_BOTTOM_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={OUT_WIDTH}:{SPLIT_BOTTOM_HEIGHT}[game];"
            f"[cam][game]vstack=inputs=2,ass='{ass_escaped}'[outv]"
        )

    return (
        f"[0:v]scale={OUT_WIDTH}:{OUT_HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={OUT_WIDTH}:{OUT_HEIGHT},gblur=sigma=25[bg];"
        f"[0:v]scale={OUT_WIDTH}:{OUT_HEIGHT}:force_original_aspect_ratio=decrease:force_divisible_by=2[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,ass='{ass_escaped}'[outv]"
    )


def render_clip(
    video_path: Path,
    ass_path: Path,
    output_path: Path,
    start_sec: float,
    end_sec: float,
    words: list[dict],
    titulo: str = "",
    layout: str = DEFAULT_LAYOUT,
    progress_to_stderr: bool = False,
) -> None:
    webcam_box: WebcamBox | None = None
    if layout in ("auto", "split"):
        webcam_box = detect_streamer_webcam(video_path, start_sec, end_sec)

    margin_v = 910 if webcam_box is not None else 340
    _build_ass(words, start_sec, end_sec, ass_path, titulo=titulo, margin_v=margin_v)

    filter_complex = _build_filter_complex(ass_path, webcam_box)
    duration = max(0.5, end_sec - start_sec)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    cmd = [
        "ffmpeg", "-y",
        "-hwaccel", "cuda",
        "-ss", f"{start_sec:.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(video_path),
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-map", "0:a:0?",
        "-c:v", NVENC_CODEC,
        "-preset", NVENC_PRESET,
        "-cq", NVENC_CQ,
        "-pix_fmt", "yuv420p",
        "-af", AUDIO_LOUDNORM,
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(tmp_output),
    ]
    try:
        run_cancellable(cmd, check=True, stdout=sys.stderr if progress_to_stderr else None)
        os.replace(tmp_output, output_path)
    except BaseException:
        tmp_output.unlink(missing_ok=True)
        raise