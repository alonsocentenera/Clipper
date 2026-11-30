from pathlib import Path

import pytest

from src.config import OUT_HEIGHT, OUT_WIDTH, SPLIT_BOTTOM_HEIGHT, SPLIT_TOP_HEIGHT
from src.render import _build_filter_complex, _escape_ass_path, _fmt_ass_time
from src.vision import WebcamBox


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


def test_build_filter_complex_blurred_background(tmp_path: Path) -> None:
    graph = _build_filter_complex(tmp_path / "subs.ass", None)

    assert f"scale={OUT_WIDTH}:{OUT_HEIGHT}:force_original_aspect_ratio=increase" in graph
    assert f"crop={OUT_WIDTH}:{OUT_HEIGHT}" in graph
    assert "gblur=sigma=25" in graph
    assert "overlay=(W-w)/2:(H-h)/2" in graph
    assert graph.endswith("[outv]")
    assert "vstack" not in graph


def test_build_filter_complex_split_screen(tmp_path: Path) -> None:
    box = WebcamBox(x=100, y=200, w=640, h=360)
    graph = _build_filter_complex(tmp_path / "subs.ass", box)

    assert f"crop={box.w}:{box.h}:{box.x}:{box.y}" in graph
    assert f"scale={OUT_WIDTH}:{SPLIT_TOP_HEIGHT}:force_original_aspect_ratio=increase" in graph
    assert f"scale={OUT_WIDTH}:{SPLIT_BOTTOM_HEIGHT}" in graph
    assert "[cam][game]vstack=inputs=2" in graph
    assert graph.endswith("[outv]")
    assert "overlay" not in graph


def test_build_filter_complex_embeds_escaped_ass_path(tmp_path: Path) -> None:
    ass_path = tmp_path / "subs.ass"
    escaped = _escape_ass_path(ass_path)

    for box in (None, WebcamBox(x=0, y=0, w=320, h=180)):
        assert f"ass='{escaped}'" in _build_filter_complex(ass_path, box)
