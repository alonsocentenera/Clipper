import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.download import (
    _local_project_id,
    download_media,
    extract_video_id,
    is_download_cached,
    write_project_metadata,
)


def _write_audio_side_effect(size: int = 2048):
    def side_effect(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"x" * size)
        return MagicMock(returncode=0)

    return side_effect


def _is_ytdlp_cmd(cmd: list[str]) -> bool:
    return len(cmd) >= 3 and cmd[:3] == [sys.executable, "-m", "yt_dlp"]


def _write_youtube_outputs_side_effect(video_size: int = 2048, audio_size: int = 2048):
    def side_effect(cmd, **kwargs):
        if _is_ytdlp_cmd(cmd):
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(b"v" * video_size)
        else:
            Path(cmd[-1]).write_bytes(b"a" * audio_size)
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
        ("https://www.youtube.com/live/LiveId12345?feature=share", "LiveId12345"),
        ("https://www.youtube.com/embed/EmbedId6789", "EmbedId6789"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s&list=PL123", "dQw4w9WgXcQ"),
    ],
)
def test_extract_video_id(url: str, expected: str) -> None:
    assert extract_video_id(url) == expected


def test_extract_video_id_falls_back_for_non_youtube_input() -> None:
    assert extract_video_id("C:/videos/stream.mp4") == "video_local"


def test_extract_video_id_hashes_unrecognized_urls_uniquely() -> None:
    a = extract_video_id("https://twitch.tv/videos/111111")
    b = extract_video_id("https://twitch.tv/videos/222222")
    assert a.startswith("url_")
    assert b.startswith("url_")
    assert a != b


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

    def test_unicode_only_stem_falls_back_to_video(self, tmp_path: Path) -> None:
        f = tmp_path / "日本語配信.mkv"
        pid = _local_project_id(f)
        assert pid.startswith("local_video_")

    def test_long_stem_is_truncated_for_windows_paths(self, tmp_path: Path) -> None:
        f = tmp_path / ("a" * 150 + ".mp4")
        pid = _local_project_id(f)
        assert len(pid) <= len("local_") + 40 + 1 + 8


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
            patch("src.download.run_cancellable") as mock_run,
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
            patch("src.download.run_cancellable") as mock_run,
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
            patch("src.download.run_cancellable") as mock_run,
        ):
            mock_run.side_effect = _write_audio_side_effect()
            project_dir, _, audio_path = download_media(str(src))

        ffmpeg_calls = [c for c in mock_run.call_args_list if "ffmpeg" in str(c)]
        assert len(ffmpeg_calls) == 1
        cmd = ffmpeg_calls[0].args[0]
        assert str(src.resolve()) in cmd
        assert str(audio_path.with_name("audio.tmp.m4a")) in cmd
        assert audio_path.exists()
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
            patch("src.download.run_cancellable") as mock_run,
        ):
            project_dir, video_path, audio_path = download_media(str(src))

        mock_run.assert_not_called()
        assert video_path == src.resolve()
        assert audio_path == project_dir / "audio.m4a"

    def test_missing_local_file_raises_file_not_found(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.mkv"
        with (
            patch("src.download.PROJECTS_DIR", tmp_path / "proyectos"),
            patch("src.download.run_cancellable") as mock_run,
            pytest.raises(FileNotFoundError, match="Local video file not found"),
        ):
            download_media(str(missing))
        mock_run.assert_not_called()

    def test_modified_local_file_invalidates_stale_cache(self, tmp_path: Path) -> None:
        src = tmp_path / "stream.mkv"
        src.write_bytes(b"v1-data")
        projects_root = tmp_path / "proyectos"

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.run_cancellable", side_effect=_write_audio_side_effect()),
        ):
            project_dir, _, _ = download_media(str(src))

        for name in ("transcript.json", "words.json", "clips.json", "clips_meta.json"):
            (project_dir / name).write_text("stale", encoding="utf-8")

        src.write_bytes(b"v2-updated-video-data")

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.run_cancellable", side_effect=_write_audio_side_effect()) as mock_run,
        ):
            download_media(str(src))

        mock_run.assert_called_once()
        for name in ("transcript.json", "words.json", "clips.json", "clips_meta.json"):
            assert not (project_dir / name).exists()

    def test_extract_audio_false_skips_ffmpeg(self, tmp_path: Path) -> None:
        src = tmp_path / "source.mp4"
        src.write_bytes(b"fake")
        with (
            patch("src.download.PROJECTS_DIR", tmp_path / "proyectos"),
            patch("src.download.run_cancellable") as mock_run,
        ):
            download_media(str(src), extract_audio=False)
        mock_run.assert_not_called()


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
            patch("src.download.run_cancellable") as mock_run,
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
            patch("src.download.run_cancellable") as mock_run,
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
            patch("src.download.run_cancellable") as mock_run,
        ):
            mock_run.side_effect = side_effect
            with pytest.raises(RuntimeError, match="No audio could be extracted"):
                download_media(str(src))

        assert not audio_path.exists()
        assert not audio_path.with_name("audio.tmp.m4a").exists()


# ---------------------------------------------------------------------------
# download_media – YouTube URLs keep the project-local video.mp4 behaviour
# ---------------------------------------------------------------------------

class TestYouTubeDownload:
    def test_youtube_url_downloads_into_project_dir(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

        projects_root = tmp_path / "proyectos"

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.run_cancellable", side_effect=_write_youtube_outputs_side_effect()) as mock_run,
        ):
            project_dir, video_path, audio_path = download_media(url)

        assert project_dir == projects_root / "dQw4w9WgXcQ"
        assert video_path == project_dir / "video.mp4"
        assert audio_path == project_dir / "audio.m4a"
        assert video_path.exists()
        assert audio_path.exists()

        cmds = [c.args[0] for c in mock_run.call_args_list]
        assert any(_is_ytdlp_cmd(c) for c in cmds)
        assert any(c[0] == "ffmpeg" for c in cmds)

    def test_youtube_audio_uses_aac_fallback_when_copy_empty(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

        def side_effect(cmd, **kwargs):
            if _is_ytdlp_cmd(cmd):
                Path(cmd[cmd.index("-o") + 1]).write_bytes(b"v" * 2048)
            else:
                Path(cmd[-1]).write_bytes(b"" if "copy" in cmd else b"a" * 2048)
            return MagicMock(returncode=0)

        with (
            patch("src.download.PROJECTS_DIR", tmp_path / "proyectos"),
            patch("src.download.run_cancellable", side_effect=side_effect) as mock_run,
        ):
            _, _, audio_path = download_media(url)

        ffmpeg_calls = [c for c in mock_run.call_args_list if "ffmpeg" in c.args[0]]
        assert len(ffmpeg_calls) == 2
        assert audio_path.stat().st_size == 2048

    def test_ytdlp_stdout_keeps_default_when_progress_not_redirected(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

        with (
            patch("src.download.PROJECTS_DIR", tmp_path / "proyectos"),
            patch("src.download.run_cancellable", side_effect=_write_youtube_outputs_side_effect()) as mock_run,
        ):
            download_media(url)

        ytdlp_call = next(c for c in mock_run.call_args_list if _is_ytdlp_cmd(c.args[0]))
        assert ytdlp_call.kwargs["stdout"] is None

    def test_ytdlp_stdout_redirected_to_stderr_for_json_progress(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

        with (
            patch("src.download.PROJECTS_DIR", tmp_path / "proyectos"),
            patch("src.download.run_cancellable", side_effect=_write_youtube_outputs_side_effect()) as mock_run,
        ):
            download_media(url, progress_to_stderr=True)

        calls = mock_run.call_args_list
        ytdlp_call = next(c for c in calls if _is_ytdlp_cmd(c.args[0]))
        ffmpeg_call = next(c for c in calls if "ffmpeg" in c.args[0])

        assert ytdlp_call.kwargs["stdout"] is sys.stderr
        assert ffmpeg_call.kwargs["stdout"] is sys.stderr

    def test_ytdlp_invoked_via_sys_executable_module(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/live/LiveId12345"

        with (
            patch("src.download.PROJECTS_DIR", tmp_path / "proyectos"),
            patch("src.download.run_cancellable", side_effect=_write_youtube_outputs_side_effect()) as mock_run,
        ):
            project_dir, _, _ = download_media(url)

        assert project_dir.name == "LiveId12345"
        first_cmd = mock_run.call_args_list[0].args[0]
        assert first_cmd[:3] == [sys.executable, "-m", "yt_dlp"]
        assert first_cmd[-1] == url

    def test_empty_ytdlp_output_raises_and_cleans_tmp_file(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        projects_root = tmp_path / "proyectos"

        def _empty_ytdlp(cmd, **kwargs):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"")
            return MagicMock(returncode=0)

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.run_cancellable", side_effect=_empty_ytdlp),
            pytest.raises(RuntimeError, match="valid video file"),
        ):
            download_media(url)

        project_dir = projects_root / "dQw4w9WgXcQ"
        assert not (project_dir / "video.mp4").exists()
        assert not (project_dir / "video.tmp.mp4").exists()


class TestDownloadCacheDetection:
    def test_url_cache_status_tracks_video_and_audio(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        projects_root = tmp_path / "proyectos"
        project_dir = projects_root / "dQw4w9WgXcQ"

        with patch("src.download.PROJECTS_DIR", projects_root):
            assert is_download_cached(url) is False

            project_dir.mkdir(parents=True)
            (project_dir / "video.mp4").write_bytes(b"video")
            assert is_download_cached(url, extract_audio=True) is False
            assert is_download_cached(url, extract_audio=False) is True

            (project_dir / "audio.m4a").write_bytes(b"a" * 2048)
            assert is_download_cached(url, extract_audio=True) is True

    def test_local_cache_status_detects_modified_source(self, tmp_path: Path) -> None:
        src = tmp_path / "stream.mp4"
        src.write_bytes(b"version-1")
        projects_root = tmp_path / "proyectos"

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.run_cancellable", side_effect=_write_audio_side_effect()),
        ):
            assert is_download_cached(str(src)) is False
            download_media(str(src))
            assert is_download_cached(str(src)) is True
            assert is_download_cached(str(src), extract_audio=False) is True

            src.write_bytes(b"version-2-modified")
            assert is_download_cached(str(src)) is False


class TestProjectMetadata:
    def test_local_ingestion_persists_project_json_with_stem_title(self, tmp_path: Path) -> None:
        src = tmp_path / "Podcast Episodio 42.mp4"
        src.write_bytes(b"fake-video")
        projects_root = tmp_path / "proyectos"

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.run_cancellable", side_effect=_write_audio_side_effect()),
        ):
            project_dir, _, _ = download_media(str(src))

        meta_path = project_dir / "project.json"
        assert meta_path.is_file()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["id"] == project_dir.name
        assert meta["title"] == "Podcast Episodio 42"
        assert meta["source"] == str(src.resolve())
        assert meta["source_type"] == "local"
        assert meta["updated_at"].endswith("Z")

    def test_youtube_download_persists_real_title_from_print_to_file(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        projects_root = tmp_path / "proyectos"

        def side_effect(cmd, **kwargs):
            if _is_ytdlp_cmd(cmd):
                title_idx = cmd.index("--print-to-file") + 2
                Path(cmd[title_idx]).write_text("Mi Vídeo Real de YouTube\n", encoding="utf-8")
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_bytes(b"v" * 2048)
            else:
                Path(cmd[-1]).write_bytes(b"a" * 2048)
            return MagicMock(returncode=0)

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.run_cancellable", side_effect=side_effect),
        ):
            project_dir, _, _ = download_media(url)

        meta = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
        assert meta["id"] == "dQw4w9WgXcQ"
        assert meta["title"] == "Mi Vídeo Real de YouTube"
        assert meta["source"] == url
        assert meta["source_type"] == "youtube"
        assert not (project_dir / "title.tmp.txt").exists()

    def test_youtube_fallback_preserves_existing_title_on_cached_run(self, tmp_path: Path) -> None:
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        projects_root = tmp_path / "proyectos"
        project_dir = projects_root / "dQw4w9WgXcQ"
        project_dir.mkdir(parents=True)
        (project_dir / "video.mp4").write_bytes(b"v" * 2048)
        (project_dir / "audio.m4a").write_bytes(b"a" * 2048)
        (project_dir / "project.json").write_text(
            json.dumps(
                {
                    "id": "dQw4w9WgXcQ",
                    "title": "Título Guardado Original",
                    "source": url,
                    "source_type": "youtube",
                    "updated_at": "2026-01-01T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )

        with (
            patch("src.download.PROJECTS_DIR", projects_root),
            patch("src.download.run_cancellable") as mock_run,
        ):
            download_media(url, extract_audio=False)

        mock_run.assert_not_called()
        meta = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
        assert meta["title"] == "Título Guardado Original"
        assert meta["updated_at"] != "2026-01-01T00:00:00Z"

    def test_write_project_metadata_creates_fallback_when_missing(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "proyectos" / "AbCdEf12345"
        project_dir.mkdir(parents=True)

        write_project_metadata(
            project_dir,
            source="https://youtu.be/AbCdEf12345",
        )

        meta = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
        assert meta["id"] == "AbCdEf12345"
        assert meta["title"] == "AbCdEf12345"
        assert meta["source_type"] == "youtube"

    def test_write_project_metadata_preserves_resolved_local_path_for_relative_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src = tmp_path / "Clip Local.mp4"
        src.write_bytes(b"fake-video")
        monkeypatch.chdir(tmp_path)
        project_dir = tmp_path / "proyectos" / _local_project_id(src)

        write_project_metadata(
            project_dir,
            source=str(src.resolve()),
            title=src.stem,
            source_type="local",
        )
        write_project_metadata(project_dir, source="Clip Local.mp4")

        meta = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
        assert meta["source"] == str(src.resolve())
        assert meta["title"] == "Clip Local"
        assert meta["source_type"] == "local"
