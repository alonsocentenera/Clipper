"""Offline tests for src/pipeline.py orchestration, CLI flags, and progress events."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import src.pipeline as _pipeline
from src.analyze import ClipSelection, analyze_transcript as _analyze_transcript
from src.pipeline import ProgressEvent, _build_parser, _load_only_render_artifacts


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_SAMPLE_CLIPS = [
    {
        "start": 10.0, "end": 45.0, "viral_score": 8,
        "title": "Test clip",
        "topic": "demo", "is_self_contained": True,
    }
]
_SAMPLE_WORDS = [{"word": "hola", "start": 10.0, "end": 10.4}]


def _write_artifacts(project_dir: Path) -> None:
    (project_dir / "clips.json").write_text(
        json.dumps(_SAMPLE_CLIPS, ensure_ascii=False), encoding="utf-8"
    )
    (project_dir / "words.json").write_text(
        json.dumps(_SAMPLE_WORDS, ensure_ascii=False), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# _load_only_render_artifacts
# ---------------------------------------------------------------------------

class TestLoadOnlyRenderArtifacts:
    def test_raises_when_clips_json_missing(self, tmp_path: Path) -> None:
        (tmp_path / "words.json").write_text("[]", encoding="utf-8")
        with pytest.raises(FileNotFoundError, match="clips.json"):
            _load_only_render_artifacts(tmp_path)

    def test_raises_when_words_json_missing(self, tmp_path: Path) -> None:
        (tmp_path / "clips.json").write_text("[]", encoding="utf-8")
        with pytest.raises(FileNotFoundError, match="words.json"):
            _load_only_render_artifacts(tmp_path)

    def test_error_message_includes_actionable_hint(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="full pipeline"):
            _load_only_render_artifacts(tmp_path)

    def test_loads_artifacts_successfully(self, tmp_path: Path) -> None:
        _write_artifacts(tmp_path)
        clips, words = _load_only_render_artifacts(tmp_path)
        assert clips == _SAMPLE_CLIPS
        assert words == _SAMPLE_WORDS


# ---------------------------------------------------------------------------
# main() --only-render integration
# ---------------------------------------------------------------------------

class TestOnlyRenderFlag:
    """Verify that --only-render skips transcribe/analyze and calls render_clip."""

    def _run_main_only_render(self, tmp_path: Path) -> tuple[MagicMock, MagicMock, MagicMock, MagicMock]:
        src_video = tmp_path / "myvideo.mp4"
        src_video.write_bytes(b"fake")

        project_dir = tmp_path / "proyectos" / "local_myvideo_abcdef01"
        project_dir.mkdir(parents=True)
        (project_dir / "clips").mkdir()
        _write_artifacts(project_dir)

        mock_download = MagicMock(return_value=(project_dir, src_video, project_dir / "audio.m4a"))
        mock_transcribe = MagicMock()
        mock_analyze = MagicMock()
        mock_render = MagicMock()

        # sys.argv[0] is the program name; argparse reads sys.argv[1:]
        argv = ["src.pipeline", str(src_video), "--only-render"]

        with (
            patch.object(_pipeline, "download_media", mock_download),
            patch.object(_pipeline, "transcribe_audio", mock_transcribe),
            patch.object(_pipeline, "analyze_transcript", mock_analyze),
            patch.object(_pipeline, "render_clip", mock_render),
            patch("sys.argv", argv),
        ):
            _pipeline.main()

        return mock_download, mock_transcribe, mock_analyze, mock_render

    def test_download_still_runs_to_obtain_video_path(self, tmp_path: Path) -> None:
        mock_download, _, _, _ = self._run_main_only_render(tmp_path)
        mock_download.assert_called_once()
        assert mock_download.call_args.kwargs["extract_audio"] is False

    def test_transcribe_skipped(self, tmp_path: Path) -> None:
        _, mock_transcribe, _, _ = self._run_main_only_render(tmp_path)
        mock_transcribe.assert_not_called()

    def test_analyze_skipped(self, tmp_path: Path) -> None:
        _, _, mock_analyze, _ = self._run_main_only_render(tmp_path)
        mock_analyze.assert_not_called()

    def test_render_called_for_each_clip(self, tmp_path: Path) -> None:
        _, _, _, mock_render = self._run_main_only_render(tmp_path)
        assert mock_render.call_count == len(_SAMPLE_CLIPS)

    def test_render_uses_video_path_returned_by_download(self, tmp_path: Path) -> None:
        _, _, _, mock_render = self._run_main_only_render(tmp_path)
        assert mock_render.call_args.kwargs["video_path"] == tmp_path / "myvideo.mp4"

    def test_render_forwards_title_field(self, tmp_path: Path) -> None:
        _, _, _, mock_render = self._run_main_only_render(tmp_path)
        assert mock_render.call_args.kwargs["title"] == "Test clip"

    def test_render_falls_back_to_legacy_titulo_field(self, tmp_path: Path) -> None:
        src_video = tmp_path / "myvideo.mp4"
        src_video.write_bytes(b"fake")
        project_dir = tmp_path / "proyectos" / "local_myvideo_abcdef01"
        project_dir.mkdir(parents=True)
        legacy_clips = [{"start": 10.0, "end": 45.0, "viral_score": 8, "titulo": "Legacy clip"}]
        (project_dir / "clips.json").write_text(json.dumps(legacy_clips), encoding="utf-8")
        (project_dir / "words.json").write_text(json.dumps(_SAMPLE_WORDS), encoding="utf-8")

        mock_render = MagicMock()
        with (
            patch.object(_pipeline, "download_media", return_value=(project_dir, src_video, project_dir / "audio.m4a")),
            patch.object(_pipeline, "render_clip", mock_render),
        ):
            _pipeline.run_pipeline(str(src_video), only_render=True)

        assert mock_render.call_args.kwargs["title"] == "Legacy clip"

    def test_missing_clips_json_exits_with_error_before_render(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        src_video = tmp_path / "myvideo.mp4"
        src_video.write_bytes(b"fake")

        project_dir = tmp_path / "proyectos" / "local_myvideo_abcdef01"
        project_dir.mkdir(parents=True)
        # Intentionally do NOT write clips.json

        mock_render = MagicMock()
        argv = ["src.pipeline", str(src_video), "--only-render"]

        with (
            patch.object(_pipeline, "download_media",
                         return_value=(project_dir, src_video, project_dir / "audio.m4a")),
            patch.object(_pipeline, "render_clip", mock_render),
            patch("sys.argv", argv),
            pytest.raises(SystemExit) as exc_info,
        ):
            _pipeline.main()

        assert exc_info.value.code == 1
        assert "clips.json" in capsys.readouterr().err
        mock_render.assert_not_called()


# ---------------------------------------------------------------------------
# main() --prompt / -p CLI argument parsing
# ---------------------------------------------------------------------------

class TestPromptFlag:
    """Verify that --prompt / -p forces re-analysis and passes user_prompt."""

    def _run_with_argv(self, tmp_path: Path, extra_args: list[str], source: str | None = None) -> MagicMock:
        project_dir = tmp_path / "proyectos" / "test_proj"
        project_dir.mkdir(parents=True)
        fake_video = project_dir / "video.mp4"
        fake_audio = project_dir / "audio.m4a"
        transcript_path = project_dir / "transcript.json"
        words_path = project_dir / "words.json"
        clips_path = project_dir / "clips.json"

        fake_video.write_bytes(b"fake")
        fake_audio.write_bytes(b"fake")
        transcript_path.write_text("[]", encoding="utf-8")
        words_path.write_text(json.dumps(_SAMPLE_WORDS), encoding="utf-8")
        clips_path.write_text(json.dumps(_SAMPLE_CLIPS), encoding="utf-8")

        mock_analyze = MagicMock(return_value=clips_path)
        src_arg = source or str(tmp_path / "video.mp4")
        argv = ["src.pipeline", src_arg, *extra_args]

        with (
            patch.object(_pipeline, "download_media", return_value=(project_dir, fake_video, fake_audio)),
            patch.object(_pipeline, "transcribe_audio", return_value=(transcript_path, words_path)),
            patch.object(_pipeline, "analyze_transcript", mock_analyze),
            patch.object(_pipeline, "render_clip", MagicMock()),
            patch("sys.argv", argv),
        ):
            _pipeline.main()

        return mock_analyze

    def test_long_prompt_flag_forces_analyze_and_passes_prompt(self, tmp_path: Path) -> None:
        mock_analyze = self._run_with_argv(tmp_path, ["--prompt", "0:00 al 0:13"])
        mock_analyze.assert_called_once()
        _, kwargs = mock_analyze.call_args
        assert kwargs["force"] is True
        assert kwargs["user_prompt"] == "0:00 al 0:13"

    def test_short_prompt_flag_with_youtube_url(self, tmp_path: Path) -> None:
        mock_analyze = self._run_with_argv(
            tmp_path,
            ["-p", "conversación de macarrones"],
            source="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
        mock_analyze.assert_called_once()
        _, kwargs = mock_analyze.call_args
        assert kwargs["force"] is True
        assert kwargs["user_prompt"] == "conversación de macarrones"

    def test_without_prompt_uses_defaults(self, tmp_path: Path) -> None:
        mock_analyze = self._run_with_argv(tmp_path, [])
        mock_analyze.assert_called_once()
        _, kwargs = mock_analyze.call_args
        assert kwargs["force"] is False
        assert kwargs["user_prompt"] is None
        assert kwargs["min_score"] == 7
        assert kwargs["max_clips"] is None

    def test_min_score_and_max_clips_flags_forwarded(self, tmp_path: Path) -> None:
        mock_analyze = self._run_with_argv(tmp_path, ["--min-score", "8", "--max-clips", "4"])
        mock_analyze.assert_called_once()
        _, kwargs = mock_analyze.call_args
        assert kwargs["min_score"] == 8
        assert kwargs["max_clips"] == 4


# ---------------------------------------------------------------------------
# --json-progress machine-readable output
# ---------------------------------------------------------------------------

def _fake_analyze(clips_path: Path, total_chunks: int = 2):
    def _analyze(transcript_path, words_path, audio_path, project_dir,
                 force=False, user_prompt=None, on_progress=None,
                 min_score=7, max_clips=None):
        if on_progress is not None:
            for chunk in range(1, total_chunks + 1):
                on_progress(chunk, total_chunks)
        return clips_path

    return _analyze


def _run_main(
    tmp_path: Path,
    extra_args: list[str],
    clips: list[dict] | None = None,
    total_chunks: int = 2,
) -> tuple[Path, MagicMock, MagicMock]:
    project_dir = tmp_path / "proyectos" / "test_proj"
    project_dir.mkdir(parents=True)
    fake_video = project_dir / "video.mp4"
    fake_audio = project_dir / "audio.m4a"
    transcript_path = project_dir / "transcript.json"
    words_path = project_dir / "words.json"
    clips_path = project_dir / "clips.json"

    fake_video.write_bytes(b"fake")
    fake_audio.write_bytes(b"fake")
    transcript_path.write_text("[]", encoding="utf-8")
    words_path.write_text(json.dumps(_SAMPLE_WORDS), encoding="utf-8")
    clips_path.write_text(
        json.dumps(clips if clips is not None else _SAMPLE_CLIPS),
        encoding="utf-8",
    )

    mock_analyze = MagicMock(side_effect=_fake_analyze(clips_path, total_chunks))
    mock_render = MagicMock()
    argv = ["src.pipeline", str(fake_video), *extra_args]

    with (
        patch.object(_pipeline, "download_media", return_value=(project_dir, fake_video, fake_audio)),
        patch.object(_pipeline, "transcribe_audio", return_value=(transcript_path, words_path)),
        patch.object(_pipeline, "analyze_transcript", mock_analyze),
        patch.object(_pipeline, "render_clip", mock_render),
        patch("sys.argv", argv),
    ):
        _pipeline.main()

    return project_dir, mock_analyze, mock_render


def _parse_stdout(capsys: pytest.CaptureFixture[str]) -> list[dict]:
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines, "expected JSON Lines on stdout"
    return [json.loads(line) for line in lines]


class TestJsonProgress:
    """--json-progress must produce strictly machine-readable stdout."""

    def test_every_stdout_line_is_valid_json_with_expected_keys(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run_main(tmp_path, ["--json-progress"])
        events = _parse_stdout(capsys)

        for event in events:
            assert {"stage", "status", "percent", "message", "data"} <= event.keys()
            assert 0 <= event["percent"] <= 100

    def test_stage_lifecycle_is_emitted(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run_main(tmp_path, ["--json-progress"])
        events = _parse_stdout(capsys)

        for stage in ("download", "transcribe", "analyze", "render"):
            statuses = [e["status"] for e in events if e["stage"] == stage]
            assert "started" in statuses
            assert "completed" in statuses

    def test_analyze_chunk_progress_emitted(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run_main(tmp_path, ["--json-progress"], total_chunks=3)
        events = _parse_stdout(capsys)

        chunk_events = [
            e for e in events if e["stage"] == "analyze" and e["status"] == "progress"
        ]
        assert [e["data"]["current_chunk"] for e in chunk_events] == [1, 2, 3]
        assert all(e["data"]["total_chunks"] == 3 for e in chunk_events)

    def test_transcribe_progress_emitted_when_callback_invoked(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        project_dir = tmp_path / "proyectos" / "test_proj"
        project_dir.mkdir(parents=True)
        fake_video = project_dir / "video.mp4"
        fake_audio = project_dir / "audio.m4a"
        transcript_path = project_dir / "transcript.json"
        words_path = project_dir / "words.json"
        clips_path = project_dir / "clips.json"

        fake_video.write_bytes(b"fake")
        fake_audio.write_bytes(b"fake")
        transcript_path.write_text("[]", encoding="utf-8")
        words_path.write_text(json.dumps(_SAMPLE_WORDS), encoding="utf-8")
        clips_path.write_text(json.dumps(_SAMPLE_CLIPS), encoding="utf-8")

        def _fake_transcribe(audio_path, proj_dir, on_progress=None):
            if on_progress is not None:
                on_progress(30.0, 60.0)
                on_progress(60.0, 60.0)
            return transcript_path, words_path

        with (
            patch.object(_pipeline, "download_media", return_value=(project_dir, fake_video, fake_audio)),
            patch.object(_pipeline, "transcribe_audio", side_effect=_fake_transcribe),
            patch.object(_pipeline, "analyze_transcript", return_value=clips_path),
            patch.object(_pipeline, "render_clip", MagicMock()),
        ):
            _pipeline.run_pipeline(str(fake_video), json_progress=True)

        events = _parse_stdout(capsys)
        t_events = [e for e in events if e["stage"] == "transcribe" and e["status"] == "progress"]
        assert [e["percent"] for e in t_events] == [50, 100]
        assert t_events[0]["data"] == {"seconds": 30.0, "total_seconds": 60.0}

    def test_render_clip_progress_emitted(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        clips = [_SAMPLE_CLIPS[0], {**_SAMPLE_CLIPS[0], "start": 50.0, "end": 80.0}]
        _run_main(tmp_path, ["--json-progress"], clips=clips)
        events = _parse_stdout(capsys)

        clip_events = [
            e for e in events if e["stage"] == "render" and e["status"] == "progress"
        ]
        assert [e["data"]["current_clip"] for e in clip_events] == [1, 2]
        assert all(e["data"]["total_clips"] == 2 for e in clip_events)
        assert [e["percent"] for e in clip_events] == [50, 100]

    def test_done_event_lists_generated_clips(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run_main(tmp_path, ["--json-progress"])
        events = _parse_stdout(capsys)

        done = events[-1]
        assert done["stage"] == "done"
        assert done["status"] == "completed"
        assert done["data"]["clips"] == [str(tmp_path / "proyectos" / "test_proj" / "clips" / "clip_01.mp4")]

    def test_download_redirects_tool_output_off_stdout(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        project_dir = tmp_path / "proyectos" / "test_proj"
        project_dir.mkdir(parents=True)
        fake_video = project_dir / "video.mp4"
        fake_audio = project_dir / "audio.m4a"
        fake_video.write_bytes(b"fake")
        fake_audio.write_bytes(b"fake")
        words_path = project_dir / "words.json"
        words_path.write_text(json.dumps(_SAMPLE_WORDS), encoding="utf-8")
        clips_path = project_dir / "clips.json"
        clips_path.write_text(json.dumps(_SAMPLE_CLIPS), encoding="utf-8")

        mock_download = MagicMock(return_value=(project_dir, fake_video, fake_audio))
        argv = ["src.pipeline", str(fake_video), "--json-progress"]

        with (
            patch.object(_pipeline, "download_media", mock_download),
            patch.object(_pipeline, "transcribe_audio",
                         return_value=(project_dir / "transcript.json", words_path)),
            patch.object(_pipeline, "analyze_transcript", MagicMock(return_value=clips_path)),
            patch.object(_pipeline, "render_clip", MagicMock()),
            patch("sys.argv", argv),
        ):
            _pipeline.main()

        assert mock_download.call_args.kwargs["progress_to_stderr"] is True

    def test_emit_progress_outputs_pure_ascii_for_unicode_payload(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _pipeline._emit_progress("render", "progress", 50, "¡Clip listo! 🎬", {"title": "Canción español"})
        raw_line = capsys.readouterr().out.strip()
        assert raw_line.isascii()
        parsed = json.loads(raw_line)
        assert parsed["message"] == "¡Clip listo! 🎬"
        assert parsed["data"]["title"] == "Canción español"

    def test_default_mode_keeps_human_readable_output(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run_main(tmp_path, [])
        out = capsys.readouterr().out
        lines = [line for line in out.splitlines() if line.strip()]

        assert "1/4 Descargando vídeo y audio..." in lines
        assert "2/4 Transcribiendo con Faster-Whisper..." in lines
        assert "3/4 Analizando mejores clips + picos de audio..." in lines
        assert any(line.startswith("4/4 Renderizando") for line in lines)
        assert "¡Terminado! Clips guardados en:" in out
        with pytest.raises(json.JSONDecodeError):
            json.loads(lines[0])


# ---------------------------------------------------------------------------
# analyze_transcript on_progress callback
# ---------------------------------------------------------------------------

class TestAnalyzeOnProgress:
    def test_callback_receives_each_chunk(self, tmp_path: Path) -> None:
        segments = [
            {"start": i * 20.0, "end": (i + 1) * 20.0, "text": "hola mundo"}
            for i in range(150)
        ]
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        audio_path = tmp_path / "audio.m4a"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text("[]", encoding="utf-8")
        audio_path.write_bytes(b"fake")

        calls: list[tuple[int, int]] = []

        with (
            patch("src.analyze._query_ollama", return_value=ClipSelection(clips=[])),
            patch("src.analyze._detect_audio_peaks", return_value=set()),
        ):
            _analyze_transcript(
                transcript_path,
                words_path,
                audio_path,
                tmp_path,
                force=True,
                on_progress=lambda current, total: calls.append((current, total)),
            )

        assert len(calls) > 1, "transcript should split into multiple chunks"
        assert {total for _, total in calls} == {len(calls)}
        assert [current for current, _ in calls] == list(range(1, len(calls) + 1))

    def test_progress_fires_only_after_chunk_query_completes(self, tmp_path: Path) -> None:
        segments = [
            {"start": i * 20.0, "end": (i + 1) * 20.0, "text": "hola mundo"}
            for i in range(150)
        ]
        transcript_path = tmp_path / "transcript.json"
        words_path = tmp_path / "words.json"
        audio_path = tmp_path / "audio.m4a"
        transcript_path.write_text(json.dumps(segments), encoding="utf-8")
        words_path.write_text("[]", encoding="utf-8")
        audio_path.write_bytes(b"fake")

        completed_queries = 0
        reported_at_query_count: list[int] = []

        def fake_query(prompt: str, **_kwargs: object) -> ClipSelection:
            nonlocal completed_queries
            completed_queries += 1
            return ClipSelection(clips=[])

        def on_progress(current: int, total: int) -> None:
            reported_at_query_count.append(completed_queries)

        with (
            patch("src.analyze._query_ollama", side_effect=fake_query),
            patch("src.analyze._detect_audio_peaks", return_value=set()),
        ):
            _analyze_transcript(
                transcript_path,
                words_path,
                audio_path,
                tmp_path,
                force=True,
                on_progress=on_progress,
            )

        assert reported_at_query_count == list(range(1, completed_queries + 1))


class TestCleanupAndCancellation:
    def test_stale_clips_and_subtitles_are_removed_on_fewer_or_zero_clips(self, tmp_path: Path) -> None:
        src_video = tmp_path / "video.mp4"
        src_video.write_bytes(b"fake")
        project_dir = tmp_path / "proyectos" / "test_proj"
        clips_dir = project_dir / "clips"
        subs_dir = project_dir / "subtitles"
        clips_dir.mkdir(parents=True)
        subs_dir.mkdir(parents=True)

        (clips_dir / "clip_01.mp4").write_bytes(b"old1")
        (clips_dir / "clip_02.mp4").write_bytes(b"old2")
        (subs_dir / "clip_01.ass").write_text("old1", encoding="utf-8")
        (subs_dir / "clip_02.ass").write_text("old2", encoding="utf-8")
        (project_dir / "clips.json").write_text("[]", encoding="utf-8")
        (project_dir / "words.json").write_text("[]", encoding="utf-8")

        with (
            patch.object(_pipeline, "download_media", return_value=(project_dir, src_video, project_dir / "audio.m4a")),
            patch.object(_pipeline, "render_clip", MagicMock()) as mock_render,
        ):
            out = _pipeline.run_pipeline(str(src_video), only_render=True)

        assert out == []
        mock_render.assert_not_called()
        assert not (clips_dir / "clip_01.mp4").exists()
        assert not (clips_dir / "clip_02.mp4").exists()
        assert not (subs_dir / "clip_01.ass").exists()
        assert not (subs_dir / "clip_02.ass").exists()

    def test_keyboard_interrupt_terminates_children_and_emits_cancelled_json(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        src_video = tmp_path / "video.mp4"
        src_video.write_bytes(b"fake")
        project_dir = tmp_path / "proyectos" / "test_proj"
        project_dir.mkdir(parents=True)

        with (
            patch.object(_pipeline, "download_media", side_effect=KeyboardInterrupt),
            patch.object(_pipeline, "terminate_active_processes") as mock_terminate,
            pytest.raises(KeyboardInterrupt),
        ):
            _pipeline.run_pipeline(str(src_video), json_progress=True)

        mock_terminate.assert_called_once()
        events = _parse_stdout(capsys)
        assert events[-1]["stage"] == "download"
        assert events[-1]["status"] == "cancelled"
        assert events[-1]["data"]["cancelled"] is True

    def test_main_keyboard_interrupt_exits_130_with_stderr_notice(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        src_video = tmp_path / "video.mp4"
        src_video.write_bytes(b"fake")

        with (
            patch.object(_pipeline, "download_media", side_effect=KeyboardInterrupt),
            patch.object(_pipeline, "terminate_active_processes"),
            patch("sys.argv", ["src.pipeline", str(src_video), "--json-progress"]),
            pytest.raises(SystemExit) as exc_info,
        ):
            _pipeline.main()

        assert exc_info.value.code == 130
        captured = capsys.readouterr()
        assert "cancelada" in captured.err.lower()
        events = [json.loads(line) for line in captured.out.splitlines() if line.strip()]
        assert events[-1]["status"] == "cancelled"

    def test_main_error_emits_json_error_event_logs_stderr_and_exits_1(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        src_video = tmp_path / "video.mp4"
        src_video.write_bytes(b"fake")

        with (
            patch.object(_pipeline, "download_media", side_effect=RuntimeError("boom failure")),
            patch("sys.argv", ["src.pipeline", str(src_video), "--json-progress"]),
            pytest.raises(SystemExit) as exc_info,
        ):
            _pipeline.main()

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "boom failure" in captured.err
        events = [json.loads(line) for line in captured.out.splitlines() if line.strip()]
        assert events[-1]["stage"] == "download"
        assert events[-1]["status"] == "error"
        assert events[-1]["data"]["error"] == "RuntimeError"
        assert "boom failure" in events[-1]["message"]


class TestProgressEventsAndCliValidation:
    def test_run_pipeline_on_event_callback_emits_typed_events_without_stdio(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        project_dir = tmp_path / "proyectos" / "test_proj"
        project_dir.mkdir(parents=True)
        fake_video = project_dir / "video.mp4"
        fake_audio = project_dir / "audio.m4a"
        transcript_path = project_dir / "transcript.json"
        words_path = project_dir / "words.json"
        clips_path = project_dir / "clips.json"
        fake_video.write_bytes(b"fake")
        fake_audio.write_bytes(b"fake")
        transcript_path.write_text("[]", encoding="utf-8")
        words_path.write_text(json.dumps(_SAMPLE_WORDS), encoding="utf-8")
        clips_path.write_text(json.dumps(_SAMPLE_CLIPS), encoding="utf-8")

        received: list[ProgressEvent] = []
        with (
            patch.object(_pipeline, "download_media", return_value=(project_dir, fake_video, fake_audio)),
            patch.object(_pipeline, "is_download_cached", return_value=True),
            patch.object(_pipeline, "transcribe_audio", return_value=(transcript_path, words_path)),
            patch.object(_pipeline, "analyze_transcript", return_value=clips_path),
            patch.object(_pipeline, "render_clip", MagicMock()),
        ):
            out = _pipeline.run_pipeline(str(fake_video), on_event=received.append)

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""
        assert len(out) == 1
        assert all(isinstance(ev, ProgressEvent) for ev in received)

        download_done = next(e for e in received if e.stage == "download" and e.status == "completed")
        assert download_done.data == {
            "project_dir": str(project_dir),
            "project_id": "test_proj",
            "cached": True,
        }
        transcribe_done = next(e for e in received if e.stage == "transcribe" and e.status == "completed")
        assert transcribe_done.data["cached"] is True
        analyze_done = next(e for e in received if e.stage == "analyze" and e.status == "completed")
        assert analyze_done.data["cached"] is True

        render_prog = next(e for e in received if e.stage == "render" and e.status == "progress")
        assert render_prog.data == {
            "current_clip": 1,
            "total_clips": 1,
            "path": str(project_dir / "clips" / "clip_01.mp4"),
            "title": "Test clip",
            "start": 10.0,
            "end": 45.0,
        }

    def test_json_progress_zero_clips_run(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, _, mock_render = _run_main(tmp_path, ["--json-progress"], clips=[])
        mock_render.assert_not_called()

        events = _parse_stdout(capsys)
        render_started = next(e for e in events if e["stage"] == "render" and e["status"] == "started")
        assert render_started["data"]["total_clips"] == 0
        assert not [e for e in events if e["stage"] == "render" and e["status"] == "progress"]
        assert events[-1]["stage"] == "done"
        assert events[-1]["data"]["clips"] == []

    def test_json_progress_cached_false_when_stages_execute_fresh(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run_main(tmp_path, ["--json-progress"], total_chunks=2)
        events = _parse_stdout(capsys)
        analyze_done = next(e for e in events if e["stage"] == "analyze" and e["status"] == "completed")
        assert analyze_done["data"]["cached"] is False

    @pytest.mark.parametrize(
        "bad_args",
        [
            ["--min-score", "0"],
            ["--min-score", "11"],
            ["--min-score", "abc"],
            ["--max-clips", "0"],
            ["--max-clips", "-3"],
            ["--max-clips", "xyz"],
        ],
    )
    def test_cli_rejects_out_of_range_min_score_and_max_clips(self, bad_args: list[str]) -> None:
        parser = _build_parser()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["video.mp4", *bad_args])
        assert exc_info.value.code == 2

    def test_cli_description_uses_clipper_brand(self) -> None:
        desc = _build_parser().description or ""
        assert "Clipper" in desc
        assert "ClipFinder1" not in desc

    def test_run_pipeline_only_render_missing_artifacts_raises_file_not_found(
        self, tmp_path: Path
    ) -> None:
        project_dir = tmp_path / "proyectos" / "empty"
        project_dir.mkdir(parents=True)
        src_video = tmp_path / "video.mp4"
        src_video.write_bytes(b"fake")

        with (
            patch.object(_pipeline, "download_media", return_value=(project_dir, src_video, project_dir / "audio.m4a")),
            pytest.raises(FileNotFoundError, match="clips.json"),
        ):
            _pipeline.run_pipeline(str(src_video), only_render=True)

    def test_run_pipeline_only_render_preserves_existing_project_json_title(
        self, tmp_path: Path
    ) -> None:
        project_dir = tmp_path / "proyectos" / "dQw4w9WgXcQ"
        project_dir.mkdir(parents=True)
        video_path = project_dir / "video.mp4"
        video_path.write_bytes(b"fake")
        (project_dir / "clips.json").write_text("[]", encoding="utf-8")
        (project_dir / "words.json").write_text("[]", encoding="utf-8")
        (project_dir / "project.json").write_text(
            json.dumps(
                {
                    "id": project_dir.name,
                    "title": "Título Original",
                    "source": "https://youtu.be/dQw4w9WgXcQ",
                    "source_type": "youtube",
                    "updated_at": "2026-01-01T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )

        with (
            patch.object(
                _pipeline,
                "download_media",
                return_value=(project_dir, video_path, project_dir / "audio.m4a"),
            ),
            patch.object(_pipeline, "render_clip"),
        ):
            _pipeline.run_pipeline("https://youtu.be/dQw4w9WgXcQ", only_render=True)

        meta = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
        assert meta["title"] == "Título Original"
        assert meta["source_type"] == "youtube"
        assert meta["updated_at"] != "2026-01-01T00:00:00Z"

    def test_run_pipeline_only_render_creates_fallback_project_json_when_missing(
        self, tmp_path: Path
    ) -> None:
        project_dir = tmp_path / "proyectos" / "dQw4w9WgXcQ"
        project_dir.mkdir(parents=True)
        video_path = project_dir / "video.mp4"
        video_path.write_bytes(b"fake")
        (project_dir / "clips.json").write_text("[]", encoding="utf-8")
        (project_dir / "words.json").write_text("[]", encoding="utf-8")

        with (
            patch.object(
                _pipeline,
                "download_media",
                return_value=(project_dir, video_path, project_dir / "audio.m4a"),
            ),
            patch.object(_pipeline, "render_clip"),
        ):
            _pipeline.run_pipeline("https://youtu.be/dQw4w9WgXcQ", only_render=True)

        meta = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
        assert meta["id"] == project_dir.name
        assert meta["title"] == project_dir.name
        assert meta["source_type"] == "youtube"
        assert meta["updated_at"].endswith("Z")
