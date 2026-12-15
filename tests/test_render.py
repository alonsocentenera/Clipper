from pathlib import Path

import pytest

from src.config import OUT_HEIGHT, OUT_WIDTH, SPLIT_BOTTOM_HEIGHT, SPLIT_TOP_HEIGHT
from src.render import (
    MIN_SUBTITLE_DURATION,
    _build_ass,
    _build_filter_complex,
    _escape_ass_path,
    _escape_ass_text,
    _fmt_ass_time,
    _subtitle_path,
)
from src.vision import WebcamBox


def _parse_ass_time(value: str) -> float:
    hours, minutes, seconds = value.strip().split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _read_dialogue_events(ass_path: Path) -> list[tuple[float, float]]:
    events = []
    for line in ass_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Dialogue:"):
            _, start, end, _ = line.split(",", 3)
            events.append((_parse_ass_time(start), _parse_ass_time(end)))
    return events


@pytest.mark.parametrize(
    ("sec", "expected"),
    [
        (0.0, "0:00:00.00"),
        (65.5, "0:01:05.50"),
        (3661.25, "1:01:01.25"),
        (1.999, "0:00:02.00"),
        (59.999, "0:01:00.00"),
        (-3.0, "0:00:00.00"),
    ],
)
def test_fmt_ass_time(sec: float, expected: str) -> None:
    assert _fmt_ass_time(sec) == expected


def test_escape_ass_path_converts_separators_and_escapes_drive_colon() -> None:
    escaped = _escape_ass_path(Path(r"C:\Users\streamer\clip.ass"))
    assert r"C\:" in escaped
    assert "\\Users" not in escaped
    assert "\\streamer" not in escaped
    assert escaped.endswith("Users/streamer/clip.ass")


def test_escape_ass_path_keeps_plain_path_intact() -> None:
    escaped = _escape_ass_path(Path("/tmp/subs/subs.ass"))
    assert escaped.endswith("/tmp/subs/subs.ass")


def test_escape_ass_path_escapes_single_quotes() -> None:
    escaped = _escape_ass_path(Path(r"C:\Users\O'Brien\clip.ass"))
    assert r"'\\\''" in escaped
    assert "O'Brien" not in escaped


def test_escape_ass_text_neutralizes_tags_and_newlines() -> None:
    escaped = _escape_ass_text("Hola\\Nmundo\n{c&H00&}")
    assert "\\N" not in escaped
    assert "\n" not in escaped
    assert "{" not in escaped
    assert "}" not in escaped


def test_build_ass_escapes_titulo_and_words(tmp_path: Path) -> None:
    ass_path = _subtitle_path(tmp_path, 1)
    words = [{"word": "{bad}\\Nword\n", "start": 0.5, "end": 1.2}]
    _build_ass(words, 0.0, 5.0, ass_path, titulo="Hook {1}\\NLine\nTwo")

    content = ass_path.read_text(encoding="utf-8")
    dialogues = [line for line in content.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogues) == 2
    assert "{1}" not in dialogues[0]
    assert "\\N" not in dialogues[0]
    assert "{BAD}" not in dialogues[1]
    assert "\\N" not in dialogues[1]


def test_subtitle_path_lives_under_project_subtitles_dir(tmp_path: Path) -> None:
    path = _subtitle_path(tmp_path, 3)

    assert path == tmp_path / "subtitles" / "clip_03.ass"
    assert path.parent != tmp_path / "clips"


def test_build_ass_writes_inside_subtitles_not_clips(tmp_path: Path) -> None:
    project_dir = tmp_path / "proyecto"
    ass_path = _subtitle_path(project_dir, 2)

    _build_ass([{"word": "hola", "start": 1.0, "end": 1.5}], 0.0, 5.0, ass_path)

    assert ass_path.exists()
    assert ass_path.parent == project_dir / "subtitles"
    assert not (project_dir / "clips" / ass_path.name).exists()


def test_build_ass_clamps_events_within_clip_bounds(tmp_path: Path) -> None:
    words = [
        {"word": "lead", "start": 4.6, "end": 5.4},
        {"word": "mid", "start": 7.0, "end": 7.5},
        {"word": "tail", "start": 9.6, "end": 10.4},
    ]
    ass_path = _subtitle_path(tmp_path, 1)

    _build_ass(words, 5.0, 10.0, ass_path, titulo="Hook")

    events = _read_dialogue_events(ass_path)
    assert events
    for start, end in events:
        assert 0.0 <= start < end <= 10.0
        assert end - start >= MIN_SUBTITLE_DURATION
    assert (0.0, 0.4) in events
    assert (4.6, 5.0) in events


def test_build_ass_drops_short_events_and_residual_tail(tmp_path: Path) -> None:
    words = [
        {"word": "lead", "start": 10.0, "end": 10.4},
        {"word": "tiny", "start": 10.5, "end": 10.6},
        {"word": "tail", "start": 14.95, "end": 15.3},
    ]
    ass_path = _subtitle_path(tmp_path, 1)

    _build_ass(words, 10.0, 15.0, ass_path)

    assert _read_dialogue_events(ass_path) == [(0.0, 0.4)]


def test_build_ass_keeps_event_exactly_at_min_duration(tmp_path: Path) -> None:
    words = [{"word": "edge", "start": 3.0, "end": 3.15}]
    ass_path = _subtitle_path(tmp_path, 1)

    _build_ass(words, 0.0, 10.0, ass_path)

    assert _read_dialogue_events(ass_path) == [(3.0, 3.15)]


def test_build_filter_complex_blurred_background(tmp_path: Path) -> None:
    graph = _build_filter_complex(tmp_path / "subs.ass", None)

    assert f"scale={OUT_WIDTH}:{OUT_HEIGHT}:force_original_aspect_ratio=increase" in graph
    assert f"crop={OUT_WIDTH}:{OUT_HEIGHT}" in graph
    assert "gblur=sigma=25" in graph
    assert f"scale={OUT_WIDTH}:{OUT_HEIGHT}:force_original_aspect_ratio=decrease:force_divisible_by=2" in graph
    assert "overlay=(W-w)/2:(H-h)/2" in graph
    assert graph.endswith("[outv]")
    assert "vstack" not in graph


def test_build_filter_complex_split_screen(tmp_path: Path) -> None:
    box = WebcamBox(x=100, y=200, w=640, h=360)
    graph = _build_filter_complex(tmp_path / "subs.ass", box)

    assert f"crop={box.w}:{box.h}:{box.x}:{box.y}" in graph
    assert f"scale={OUT_WIDTH}:{SPLIT_TOP_HEIGHT}:force_original_aspect_ratio=increase" in graph
    assert r"crop=min(iw\,ih*9/8):ih:(iw-min(iw\,ih*9/8))/2:0" in graph
    assert f"scale={OUT_WIDTH}:{SPLIT_BOTTOM_HEIGHT}" in graph
    assert "[cam][game]vstack=inputs=2" in graph
    assert graph.endswith("[outv]")
    assert "overlay" not in graph


def test_build_filter_complex_embeds_escaped_ass_path(tmp_path: Path) -> None:
    ass_path = tmp_path / "subs.ass"
    escaped = _escape_ass_path(ass_path)

    for box in (None, WebcamBox(x=0, y=0, w=320, h=180)):
        assert f"ass='{escaped}'" in _build_filter_complex(ass_path, box)
