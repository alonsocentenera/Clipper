import hashlib
import re
import shutil
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.download import extract_video_id, _local_project_id, download_media


def _write_audio_side_effect(size: int = 2048):
    def side_effect(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"x" * size)
        return MagicMock(returncode=0)

    return side_effect


# ---------------------------------------------------------------------------
# extract_video_id  (backward-compatibility)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/abc123XYZ_-", "abc123XYZ_-"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s&list=PL123", "dQw4w9WgXcQ"),
    ],
)
def test_extract_video_id(url: str, expected: str) -> None:
    assert extract_video_id(url) == expected


def test_extract_video_id_falls_back_for_non_youtube_input() -> None:
    assert extract_video_id("C:/videos/stream.mp4") == "video_local"


# ---------------------------------------------------------------------------
# _local_project_id
# ---------------------------------------------------------------------------

class TestLocalProjectId:
    def test_starts_with_local_prefix(self, tmp_path: Path) -> None:
        f = tmp_path / "my_video.mp4"
        pid = _local_project_id(f)
        assert pid.startswith("local_")

    def test_stem_is_sanitized(self, tmp_path: Path) -> None:
        # Spaces and special chars must be replaced with underscores
        f = tmp_path / "My Video (2024)!.mp4"
        pid = _local_project_id(f)
        # Only lowercase alphanumerics and underscores between "local_" and the sha digest
        inner = pid[len("local_"):]
        stem_part = "_".join(inner.split("_")[:-1])  # everything before the last _<digest>
        assert re.fullmatch(r"[a-z0-9_]+", stem_part)

    def test_deterministic_for_same_path(self, tmp_path: Path) -> None:
        f = tmp_path / "stream.mp4"
        assert _local_project_id(f) == _local_project_id(f)

    def test_distinct_for_different_paths(self, tmp_path: Path) -> None:
        a = tmp_path / "alpha.mp4"
        b = tmp_path / "beta.mp4"
        assert _local_project_id(a) != _local_project_id(b)

    def test_digest_length_is_8_chars(self, tmp_path: Path) -> None:
        f = tmp_path / "clip.mp4"
        pid = _local_project_id(f)
        digest = pid.rsplit("_", 1)[-1]
        assert len(digest) == 8


# ---------------------------------------------------------------------------
# download_media – local file ingestion (ffmpeg subprocess mocked)
# ---------------------------------------------------------------------------

class TestLocalIngestion:
    def test_local_video_is_not_copied_into_project_dir(self, tmp_path: Path) -> None:
        src = tmp_path / "source.mp4"
        src.write_bytes(b"fake-video-data")

        projects_root = tmp_path / "proyectos"

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run,
        ):
            mock_run.side_effect = _write_audio_side_effect()
            project_dir, video_path, audio_path = download_media(str(src))

        assert video_path == src.resolve()
        assert not (project_dir / "video.mp4").exists()
        assert audio_path == project_dir / "audio.m4a"
        assert project_dir.parent == projects_root

    def test_relative_source_returns_resolved_original_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        src = tmp_path / "source.mp4"
        src.write_bytes(b"fake-video-data")
        monkeypatch.chdir(tmp_path)

        projects_root = tmp_path / "proyectos"

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run,
        ):
            mock_run.side_effect = _write_audio_side_effect()
            _, video_path, _ = download_media("source.mp4")

        assert video_path == src.resolve()

    def test_ffmpeg_reads_original_video_and_writes_project_audio(self, tmp_path: Path) -> None:
        src = tmp_path / "myclip.mp4"
        src.write_bytes(b"data")

        projects_root = tmp_path / "proyectos"

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run,
        ):
            mock_run.side_effect = _write_audio_side_effect()
            project_dir, _, audio_path = download_media(str(src))

        ffmpeg_calls = [c for c in mock_run.call_args_list if "ffmpeg" in str(c)]
        assert len(ffmpeg_calls) == 1
        cmd = ffmpeg_calls[0].args[0]
        assert str(src.resolve()) in cmd
        assert str(audio_path) in cmd
        assert audio_path.parent == project_dir

    def test_skips_audio_extraction_when_audio_already_present(self, tmp_path: Path) -> None:
        src = tmp_path / "source.mp4"
        src.write_bytes(b"fake-video-data")

        projects_root = tmp_path / "proyectos"
        project_dir = projects_root / _local_project_id(src)
        project_dir.mkdir(parents=True)
        (project_dir / "audio.m4a").write_bytes(b"x" * 2048)

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run,
        ):
            project_dir, video_path, audio_path = download_media(str(src))

        mock_run.assert_not_called()
        assert video_path == src.resolve()
        assert audio_path == project_dir / "audio.m4a"


# ---------------------------------------------------------------------------
# download_media – local audio extraction fallbacks
# ---------------------------------------------------------------------------

class TestLocalAudioFallback:
    def test_empty_cached_audio_triggers_reextraction(self, tmp_path: Path) -> None:
        src = tmp_path / "source.mkv"
        src.write_bytes(b"fake-video-data")

        projects_root = tmp_path / "proyectos"
        project_dir = projects_root / _local_project_id(src)
        project_dir.mkdir(parents=True)
        audio_path = project_dir / "audio.m4a"
        audio_path.write_bytes(b"")

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run,
        ):
            mock_run.side_effect = _write_audio_side_effect()
            _, _, returned_audio = download_media(str(src))

        assert mock_run.called
        assert "copy" in mock_run.call_args.args[0]
        assert returned_audio.stat().st_size >= 1024

    def test_empty_copy_output_triggers_aac_fallback(self, tmp_path: Path) -> None:
        src = tmp_path / "source.mkv"
        src.write_bytes(b"fake-video-data")

        projects_root = tmp_path / "proyectos"

        def side_effect(cmd, **kwargs):
            output = Path(cmd[-1])
            output.write_bytes(b"" if "copy" in cmd else b"x" * 2048)
            return MagicMock(returncode=0)

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run,
        ):
            mock_run.side_effect = side_effect
            _, _, audio_path = download_media(str(src))

        ffmpeg_calls = [c for c in mock_run.call_args_list if "ffmpeg" in c.args[0]]
        assert len(ffmpeg_calls) == 2
        assert "copy" in ffmpeg_calls[0].args[0]
        fallback_cmd = ffmpeg_calls[1].args[0]
        assert "aac" in fallback_cmd
        assert "192k" in fallback_cmd
        assert audio_path.stat().st_size >= 1024

    def test_empty_after_fallback_raises_runtime_error(self, tmp_path: Path) -> None:
        src = tmp_path / "source.mkv"
        src.write_bytes(b"fake-video-data")

        projects_root = tmp_path / "proyectos"
        audio_path = projects_root / _local_project_id(src) / "audio.m4a"

        def side_effect(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"")
            return MagicMock(returncode=0)

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run,
        ):
            mock_run.side_effect = side_effect
            with pytest.raises(RuntimeError, match="No audio could be extracted"):
                download_media(str(src))

        assert not audio_path.exists()


# ---------------------------------------------------------------------------
# download_media – YouTube URLs keep the project-local video.mp4 behaviour
# ---------------------------------------------------------------------------

class TestYouTubeDownload:
    def test_youtube_url_downloads_into_project_dir(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

        projects_root = tmp_path / "proyectos"

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=0)
            project_dir, video_path, audio_path = download_media(url)

        assert project_dir == projects_root / "dQw4w9WgXcQ"
        assert video_path == project_dir / "video.mp4"
        assert audio_path == project_dir / "audio.m4a"

        cmd_strings = [str(c) for c in mock_run.call_args_list]
        assert any("yt-dlp" in c for c in cmd_strings)
        assert any("ffmpeg" in c for c in cmd_strings)

    def test_ytdlp_stdout_keeps_default_when_progress_not_redirected(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

        with (
            patch("src.download.PROJECTS_DIR", tmp_path / "proyectos"),
            patch("src.download.subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=0)
            download_media(url)

        ytdlp_call = next(c for c in mock_run.call_args_list if "yt-dlp" in c.args[0])
        assert ytdlp_call.kwargs["stdout"] is None

    def test_ytdlp_stdout_redirected_to_stderr_for_json_progress(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

        with (
            patch("src.download.PROJECTS_DIR", tmp_path / "proyectos"),
            patch("src.download.subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=0)
            download_media(url, progress_to_stderr=True)

        calls = mock_run.call_args_list
        ytdlp_call = next(c for c in calls if "yt-dlp" in c.args[0])
        ffmpeg_call = next(c for c in calls if "ffmpeg" in c.args[0])

        assert ytdlp_call.kwargs["stdout"] is sys.stderr
        assert ffmpeg_call.kwargs.get("stdout") is None
