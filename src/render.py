from bisect import bisect_left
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
_MAX_GROUP_WORDS = 3
_MAX_GROUP_CHARS = 24
_GROUP_PAUSE_GAP = 0.50
_FLICKER_BRIDGE_GAP = 0.30
_SENTENCE_END_PUNCT = frozenset(".?!")


def subtitle_path(project_dir: Path, clip_index: int) -> Path:
    """Return the .ass subtitle path for a 1-based clip index."""
    return project_dir / "subtitles" / f"clip_{clip_index:02d}.ass"


def _slice_words_in_range(
    words: list[dict],
    start_sec: float,
    end_sec: float,
    word_starts: list[float] | None = None,
) -> list[dict]:
    if not words or start_sec >= end_sec:
        return []
    starts = word_starts if word_starts is not None else [w["start"] for w in words]
    # Look back 10s so words starting before start_sec that overlap into the clip are included.
    lo = bisect_left(starts, start_sec - 10.0)
    hi = bisect_left(starts, end_sec)
    return [w for w in words[lo:hi] if w["end"] > start_sec and w["start"] < end_sec]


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


def _group_subtitle_words(clip_words: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    current: list[dict] = []
    current_chars = 0
    for item in clip_words:
        word_text = item["word"].strip()
        if current:
            prev = current[-1]
            prev_text = prev["word"].strip()
            pause = float(item["start"]) - float(prev["end"])
            ends_sentence = bool(prev_text) and prev_text[-1:] in _SENTENCE_END_PUNCT
            would_exceed_chars = current_chars + 1 + len(word_text) > _MAX_GROUP_CHARS
            if (
                len(current) >= _MAX_GROUP_WORDS
                or pause > _GROUP_PAUSE_GAP
                or ends_sentence
                or would_exceed_chars
            ):
                groups.append(current)
                current = []
                current_chars = 0
        current.append(item)
        current_chars += (1 if len(current) > 1 else 0) + len(word_text)
    if current:
        groups.append(current)
    return groups


def _build_ass(
    words: list[dict],
    start_sec: float,
    end_sec: float,
    ass_path: Path,
    title: str = "",
    margin_v: int = 340,
    word_starts: list[float] | None = None,
) -> None:
    clip_duration = max(0.0, end_sec - start_sec)
    clip_words = _slice_words_in_range(words, start_sec, end_sec, word_starts=word_starts)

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
    if title:
        hook_end = min(3.2, clip_duration)
        if _meets_min_duration(0.0, hook_end):
            events.append(
                f"Dialogue: 1,0:00:00.00,{_fmt_ass_time(hook_end)},HookTitle,,0,0,0,,{_escape_ass_text(title.upper())}"
            )

    # Pre-clamp word timings against the next word so overlapping ASR bounds never stack lines.
    timed_words = []
    for idx, item in enumerate(clip_words):
        w_start = max(0.0, float(item["start"]) - start_sec)
        w_end = min(clip_duration, float(item["end"]) - start_sec)
        if idx + 1 < len(clip_words):
            next_start = max(0.0, float(clip_words[idx + 1]["start"]) - start_sec)
            w_end = min(w_end, max(w_start, next_start))
        timed_words.append({**item, "_rel_start": w_start, "_rel_end": w_end})

    # Highlight the active word in electric yellow across grouped phrases.
    for group in _group_subtitle_words(timed_words):
        kept = [
            (j, item["_rel_start"], item["_rel_end"])
            for j, item in enumerate(group)
            if _meets_min_duration(item["_rel_start"], item["_rel_end"])
        ]
        for pos in range(len(kept) - 1):
            j_curr, s_curr, e_curr = kept[pos]
            _, s_next, _ = kept[pos + 1]
            if 0.0 < s_next - e_curr <= _FLICKER_BRIDGE_GAP:
                kept[pos] = (j_curr, s_curr, s_next)

        for idx, w_start, w_end in kept:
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
            f"[0:v]setpts=PTS-STARTPTS,split=2[vcam][vgame];"
            f"[vcam]crop={webcam_box.w}:{webcam_box.h}:{webcam_box.x}:{webcam_box.y},"
            f"scale={OUT_WIDTH}:{SPLIT_TOP_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={OUT_WIDTH}:{SPLIT_TOP_HEIGHT}[cam];"
            f"[vgame]crop=min(iw\\,ih*9/8):ih:(iw-min(iw\\,ih*9/8))/2:0,"
            f"scale={OUT_WIDTH}:{SPLIT_BOTTOM_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={OUT_WIDTH}:{SPLIT_BOTTOM_HEIGHT}[game];"
            f"[cam][game]vstack=inputs=2,ass='{ass_escaped}'[outv]"
        )

    bg_w = OUT_WIDTH // 4
    bg_h = OUT_HEIGHT // 4
    return (
        f"[0:v]setpts=PTS-STARTPTS,split=2[vbg][vfg];"
        f"[vbg]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase,"
        f"crop={bg_w}:{bg_h},gblur=sigma=6,scale={OUT_WIDTH}:{OUT_HEIGHT}:flags=bilinear[bg];"
        f"[vfg]scale={OUT_WIDTH}:{OUT_HEIGHT}:force_original_aspect_ratio=decrease:force_divisible_by=2[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,ass='{ass_escaped}'[outv]"
    )


def render_clip(
    video_path: Path,
    ass_path: Path,
    output_path: Path,
    start_sec: float,
    end_sec: float,
    words: list[dict],
    title: str = "",
    layout: str = DEFAULT_LAYOUT,
    progress_to_stderr: bool = False,
    word_starts: list[float] | None = None,
) -> None:
    """Render a vertical 9:16 clip with burned-in ASS subtitles using FFmpeg NVENC."""
    webcam_box: WebcamBox | None = None
    if layout in ("auto", "split"):
        webcam_box = detect_streamer_webcam(video_path, start_sec, end_sec)
        if layout == "split" and webcam_box is None:
            print(
                "Warning: --layout split requested but no webcam detected; falling back to standard layout.",
                file=sys.stderr,
            )

    margin_v = 910 if webcam_box is not None else 340
    _build_ass(
        words,
        start_sec,
        end_sec,
        ass_path,
        title=title,
        margin_v=margin_v,
        word_starts=word_starts,
    )

    filter_complex = _build_filter_complex(ass_path, webcam_box)
    duration = max(0.5, end_sec - start_sec)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    cmd = [
        "ffmpeg", "-y",
        "-hwaccel", "cuda",
        "-ss", f"{start_sec:.3f}",
        "-i", str(video_path),
        "-t", f"{duration:.3f}",
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-map", "0:a:0?",
        "-c:v", NVENC_CODEC,
        "-preset", NVENC_PRESET,
        "-rc", "vbr",
        "-b:v", "0",
        "-cq", NVENC_CQ,
        "-pix_fmt", "yuv420p",
        "-af", f"asetpts=PTS-STARTPTS,{AUDIO_LOUDNORM}",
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