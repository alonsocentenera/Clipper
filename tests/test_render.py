from pathlib import Path
from unittest.mock import patch

import pytest

from src.config import OUT_HEIGHT, OUT_WIDTH, SPLIT_BOTTOM_HEIGHT, SPLIT_TOP_HEIGHT
from src.render import (
    MIN_SUBTITLE_DURATION,
    _build_ass,
    _build_filter_complex,
    _escape_ass_path,
    _escape_ass_text,
    _fmt_ass_time,
    _group_subtitle_words,
    subtitle_path,
    render_clip,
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


def test_build_ass_escapes_title_and_words(tmp_path: Path) -> None:
    ass_path = subtitle_path(tmp_path, 1)
    words = [{"word": "{bad}\\Nword\n", "start": 0.5, "end": 1.2}]
    _build_ass(words, 0.0, 5.0, ass_path, title="Hook {1}\\NLine\nTwo")

    content = ass_path.read_text(encoding="utf-8")
    dialogues = [line for line in content.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogues) == 2
    assert "{1}" not in dialogues[0]
    assert "\\N" not in dialogues[0]
    assert "{BAD}" not in dialogues[1]
    assert "\\N" not in dialogues[1]


def testsubtitle_path_lives_under_project_subtitles_dir(tmp_path: Path) -> None:
    path = subtitle_path(tmp_path, 3)

    assert path == tmp_path / "subtitles" / "clip_03.ass"
    assert path.parent != tmp_path / "clips"


def test_build_ass_writes_inside_subtitles_not_clips(tmp_path: Path) -> None:
    project_dir = tmp_path / "proyecto"
    ass_path = subtitle_path(project_dir, 2)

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
    ass_path = subtitle_path(tmp_path, 1)

    _build_ass(words, 5.0, 10.0, ass_path, title="Hook")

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
    ass_path = subtitle_path(tmp_path, 1)

    _build_ass(words, 10.0, 15.0, ass_path)

    assert _read_dialogue_events(ass_path) == [(0.0, 0.4)]


def test_build_ass_keeps_event_exactly_at_min_duration(tmp_path: Path) -> None:
    words = [{"word": "edge", "start": 3.0, "end": 3.15}]
    ass_path = subtitle_path(tmp_path, 1)

    _build_ass(words, 0.0, 10.0, ass_path)

    assert _read_dialogue_events(ass_path) == [(3.0, 3.15)]


def test_build_filter_complex_blurred_background(tmp_path: Path) -> None:
    graph = _build_filter_complex(tmp_path / "subs.ass", None)

    assert "setpts=PTS-STARTPTS" in graph
    assert "scale=270:480:force_original_aspect_ratio=increase" in graph
    assert "crop=270:480" in graph
    assert "gblur=sigma=6" in graph
    assert f"scale={OUT_WIDTH}:{OUT_HEIGHT}:flags=bilinear[bg]" in graph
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


def test_build_ass_prevents_overlapping_dialogue_intervals(tmp_path: Path) -> None:
    words = [
        {"word": "uno", "start": 0.0, "end": 0.9},
        {"word": "dos", "start": 0.5, "end": 1.4},
        {"word": "tres", "start": 1.1, "end": 1.8},
    ]
    ass_path = subtitle_path(tmp_path, 1)

    _build_ass(words, 0.0, 3.0, ass_path)

    events = _read_dialogue_events(ass_path)
    assert len(events) == 3
    for (_, prev_end), (next_start, _) in zip(events, events[1:]):
        assert prev_end <= next_start


def test_group_subtitle_words_splits_on_pause_sentence_end_and_char_limit() -> None:
    words = [
        {"word": "Hola.", "start": 0.0, "end": 0.4},
        {"word": "Siguiente", "start": 0.45, "end": 0.8},
        {"word": "pausa", "start": 1.6, "end": 2.0},
        {"word": "superlargapalabra1", "start": 2.1, "end": 2.5},
        {"word": "superlargapalabra2", "start": 2.55, "end": 3.0},
    ]
    groups = _group_subtitle_words(words)
    assert [[w["word"] for w in g] for g in groups] == [
        ["Hola."],
        ["Siguiente"],
        ["pausa", "superlargapalabra1"],
        ["superlargapalabra2"],
    ]


def test_build_ass_bridges_short_middle_word_without_flicker(tmp_path: Path) -> None:
    words = [
        {"word": "uno", "start": 0.0, "end": 0.4},
        {"word": "y", "start": 0.42, "end": 0.50},
        {"word": "dos", "start": 0.55, "end": 1.0},
    ]
    ass_path = subtitle_path(tmp_path, 1)

    _build_ass(words, 0.0, 2.0, ass_path)

    assert _read_dialogue_events(ass_path) == [(0.0, 0.55), (0.55, 1.0)]


def test_render_clip_command_flags_margin_and_atomic_output(tmp_path: Path) -> None:
    video_path = tmp_path / "source.mp4"
    video_path.write_bytes(b"fake")
    ass_path = subtitle_path(tmp_path, 1)
    out_path = tmp_path / "clips" / "clip_01.mp4"
    words = [{"word": "hola", "start": 10.2, "end": 10.8}]

    def _fake_run(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"rendered-mp4")

    with (
        patch("src.render.detect_streamer_webcam", return_value=WebcamBox(0, 0, 320, 240)),
        patch("src.render.run_cancellable", side_effect=_fake_run) as mock_run,
    ):
        render_clip(video_path, ass_path, out_path, 10.0, 15.0, words, title="Test", layout="auto")

    cmd = mock_run.call_args.args[0]
    assert cmd.index("-ss") < cmd.index("-i") < cmd.index("-t")
    assert "-hwaccel" in cmd and cmd[cmd.index("-hwaccel") + 1] == "cuda"
    assert "-c:v" in cmd and cmd[cmd.index("-c:v") + 1] == "h264_nvenc"
    assert "-rc" in cmd and cmd[cmd.index("-rc") + 1] == "vbr"
    assert "-b:v" in cmd and cmd[cmd.index("-b:v") + 1] == "0"
    assert "-map" in cmd and "0:a:0?" in cmd
    assert "asetpts=PTS-STARTPTS," in cmd[cmd.index("-af") + 1]
    assert out_path.read_bytes() == b"rendered-mp4"
    assert not out_path.with_name("clip_01.tmp.mp4").exists()
    assert ",910,1" in ass_path.read_text(encoding="utf-8")


def test_render_clip_split_warns_when_no_webcam_detected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video_path = tmp_path / "source.mp4"
    video_path.write_bytes(b"fake")
    ass_path = subtitle_path(tmp_path, 1)
    out_path = tmp_path / "clips" / "clip_01.mp4"

    def _fake_run(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"rendered-mp4")

    with (
        patch("src.render.detect_streamer_webcam", return_value=None),
        patch("src.render.run_cancellable", side_effect=_fake_run),
    ):
        render_clip(video_path, ass_path, out_path, 0.0, 5.0, [], layout="split")

    assert "falling back to standard layout" in capsys.readouterr().err
    assert ",340,1" in ass_path.read_text(encoding="utf-8")


def test_render_clip_standard_layout_skips_webcam_detection_and_uses_blur(tmp_path: Path) -> None:
    video_path = tmp_path / "source.mp4"
    video_path.write_bytes(b"fake")
    ass_path = subtitle_path(tmp_path, 1)
    out_path = tmp_path / "clips" / "clip_01.mp4"

    def _fake_run(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"rendered-mp4")

    with (
        patch("src.render.detect_streamer_webcam") as mock_detect,
        patch("src.render.run_cancellable", side_effect=_fake_run) as mock_run,
    ):
        render_clip(
            video_path,
            ass_path,
            out_path,
            0.0,
            5.0,
            [{"word": "hola", "start": 1.0, "end": 1.5}],
            title="Standard",
            layout="standard",
            progress_to_stderr=True,
        )

    mock_detect.assert_not_called()
    cmd = mock_run.call_args.args[0]
    filter_graph = cmd[cmd.index("-filter_complex") + 1]
    assert "gblur=sigma=6" in filter_graph
    assert "vstack" not in filter_graph
    assert mock_run.call_args.kwargs["stdout"] is not None
    assert ",340,1" in ass_path.read_text(encoding="utf-8")


def test_render_clip_split_layout_with_webcam_uses_vstack_and_apostrophe_ass_path(
    tmp_path: Path,
) -> None:
    project_dir = tmp_path / "O'Brien_project"
    video_path = project_dir / "source.mp4"
    project_dir.mkdir(parents=True)
    video_path.write_bytes(b"fake")
    ass_path = subtitle_path(project_dir, 1)
    out_path = project_dir / "clips" / "clip_01.mp4"

    def _fake_run(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"rendered-mp4")

    with (
        patch("src.render.detect_streamer_webcam", return_value=WebcamBox(20, 40, 320, 240)),
        patch("src.render.run_cancellable", side_effect=_fake_run) as mock_run,
    ):
        render_clip(video_path, ass_path, out_path, 0.0, 5.0, [], layout="split")

    cmd = mock_run.call_args.args[0]
    filter_graph = cmd[cmd.index("-filter_complex") + 1]
    assert "vstack=inputs=2" in filter_graph
    assert r"'\\\''" in filter_graph
    assert ",910,1" in ass_path.read_text(encoding="utf-8")


def test_render_clip_cleans_temp_file_when_ffmpeg_fails(tmp_path: Path) -> None:
    video_path = tmp_path / "source.mp4"
    video_path.write_bytes(b"fake")
    ass_path = subtitle_path(tmp_path, 1)
    out_path = tmp_path / "clips" / "clip_01.mp4"

    def _failing_run(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"partial")
        raise RuntimeError("ffmpeg boom")

    with (
        patch("src.render.detect_streamer_webcam", return_value=None),
        patch("src.render.run_cancellable", side_effect=_failing_run),
        pytest.raises(RuntimeError, match="ffmpeg boom"),
    ):
        render_clip(video_path, ass_path, out_path, 0.0, 5.0, [], layout="standard")

    assert not out_path.exists()
    assert not out_path.with_name("clip_01.tmp.mp4").exists()


def test_build_ass_with_precomputed_word_starts_matches_large_transcript(tmp_path: Path) -> None:
    words = [
        {"word": f"w{i}", "start": i * 0.5, "end": i * 0.5 + 0.4}
        for i in range(500)
    ]
    word_starts = [w["start"] for w in words]
    ass_a = subtitle_path(tmp_path / "a", 1)
    ass_b = subtitle_path(tmp_path / "b", 1)

    _build_ass(words, 100.2, 105.2, ass_a, title="Slice")
    _build_ass(words, 100.2, 105.2, ass_b, title="Slice", word_starts=word_starts)

    content = ass_b.read_text(encoding="utf-8")
    assert ass_a.read_text(encoding="utf-8") == content
    events = _read_dialogue_events(ass_b)
    assert len(events) > 1
    assert "W200" in content
    assert (0.0, 0.3) in events
