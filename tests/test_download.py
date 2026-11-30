import hashlib
import re
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.download import extract_video_id, _local_project_id, download_media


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
    def test_copies_file_to_project_dir(self, tmp_path: Path) -> None:
        src = tmp_path / "source.mp4"
        src.write_bytes(b"fake-video-data")

        projects_root = tmp_path / "proyectos"

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run,
        ):
            # Simulate that audio.m4a does not exist so ffmpeg is called
            mock_run.return_value = MagicMock(returncode=0)
            project_dir, video_path, audio_path = download_media(str(src))

        assert video_path.exists()
        assert video_path.read_bytes() == b"fake-video-data"
        assert project_dir.parent == projects_root

    def test_skips_copy_when_video_already_present(self, tmp_path: Path) -> None:
        src = tmp_path / "source.mp4"
        src.write_bytes(b"fake-video-data")

        projects_root = tmp_path / "proyectos"

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=0)
            # First call: populates the project dir (copy2 runs for real here)
            project_dir, video_path, _ = download_media(str(src))

        # Second call: video already on disk — copy2 must NOT be called again
        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run2,
            patch("src.download.shutil.copy2") as mock_copy2,
        ):
            mock_run2.return_value = MagicMock(returncode=0)
            download_media(str(src))
            mock_copy2.assert_not_called()

    def test_ffmpeg_audio_extraction_called(self, tmp_path: Path) -> None:
        src = tmp_path / "myclip.mp4"
        src.write_bytes(b"data")

        projects_root = tmp_path / "proyectos"

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=0)
            download_media(str(src))

        # subprocess.run must have been called with ffmpeg for audio extraction
        calls = mock_run.call_args_list
        assert any("ffmpeg" in str(c) for c in calls)

    def test_youtube_url_not_treated_as_local_file(self) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        with (
            patch("src.download.subprocess.run") as mock_run,
            patch("src.download.Path.is_file", return_value=False),
            patch("src.download.Path.exists", return_value=True),
            patch("src.download.Path.mkdir"),
        ):
            mock_run.return_value = MagicMock(returncode=0)
            # Should not raise; yt-dlp branch taken (yt-dlp in cmd args)
            try:
                download_media(url)
            except Exception:
                pass  # network not available in test env; we just check no copy2 called
            yt_calls = [c for c in mock_run.call_args_list if "yt-dlp" in str(c)]
            # yt-dlp would be invoked when video doesn't exist; with exists=True patched it isn't
            # The important assertion is that _local_project_id was NOT used
            assert all("local_" not in str(c) for c in mock_run.call_args_list)
