"""Offline tests for pipeline.py --only-render behaviour."""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Block heavy GPU dependencies absent in the test environment.
# Must happen before src.pipeline is first imported.
# ---------------------------------------------------------------------------
sys.modules.setdefault("faster_whisper", MagicMock())
sys.modules.setdefault("torch", MagicMock())
sys.modules.setdefault("cv2", MagicMock())

import src.pipeline as _pipeline  # noqa: E402
from src.pipeline import _load_only_render_artifacts  # noqa: E402


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_SAMPLE_CLIPS = [
    {
        "start": 10.0, "end": 45.0, "viral_score": 8,
        "titulo": "Test clip", "title": "Test clip",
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

    def test_missing_clips_json_raises_before_render(self, tmp_path: Path) -> None:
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
        ):
            with pytest.raises(FileNotFoundError, match="clips.json"):
                _pipeline.main()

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
