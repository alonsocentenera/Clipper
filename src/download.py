from pathlib import Path
import hashlib
import re
import subprocess
import sys
from src.config import PROJECTS_DIR


def extract_video_id(url: str) -> str:
    """Extract an 11-character YouTube video ID from a URL, or fall back to 'video_local'."""
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url)
    return match.group(1) if match else "video_local"


MIN_AUDIO_BYTES = 1024


def _has_valid_audio(audio_path: Path) -> bool:
    return audio_path.exists() and audio_path.stat().st_size >= MIN_AUDIO_BYTES


def _extract_audio(video_path: Path, audio_path: Path) -> None:
    """Extract audio, falling back to AAC re-encoding when stream copy yields no data.

    Some containers (e.g. older OBS MKV recordings) report an audio stream that
    FFmpeg cannot copy into M4A, exiting 0 while leaving an empty file.
    """
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vn", "-c:a", "copy", str(audio_path),
            ],
            check=True,
        )
    except subprocess.CalledProcessError:
        pass

    if not _has_valid_audio(audio_path):
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(video_path),
                    "-vn", "-c:a", "aac", "-b:a", "192k", str(audio_path),
                ],
                check=True,
            )
        except subprocess.CalledProcessError:
            pass

    if not _has_valid_audio(audio_path):
        audio_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"No audio could be extracted from '{video_path}': FFmpeg produced an "
            f"empty or missing audio file at '{audio_path}'. The source may be "
            "silent or contain an unsupported audio stream."
        )


def _local_project_id(file_path: Path) -> str:
    """Build a deterministic project ID for a local file: local_<stem>_<sha1[:8]>.

    The stem is lowercased and non-alphanumeric characters replaced with underscores
    so the directory name is safe on all filesystems. The sha1 digest is computed
    from the resolved absolute path, not the file contents, so it is fast and stable.
    """
    stem = re.sub(r"[^a-z0-9]+", "_", file_path.stem.lower()).strip("_")
    digest = hashlib.sha1(str(file_path.resolve()).encode()).hexdigest()[:8]
    return f"local_{stem}_{digest}"


def _ingest_local(source: Path) -> tuple[Path, Path, Path]:
    video_path = source.resolve()
    project_id = _local_project_id(video_path)
    project_dir = PROJECTS_DIR / project_id
    project_dir.mkdir(parents=True, exist_ok=True)

    audio_path = project_dir / "audio.m4a"

    if not _has_valid_audio(audio_path):
        _extract_audio(video_path, audio_path)

    return project_dir, video_path, audio_path


def download_media(source: str, progress_to_stderr: bool = False) -> tuple[Path, Path, Path]:
    """Download or ingest a video from a YouTube URL or a local file path.

    When ``progress_to_stderr`` is set, yt-dlp's stdout is redirected to stderr so
    machine-readable progress emitted on stdout by callers stays parseable.
    """
    candidate = Path(source)
    if candidate.is_file():
        return _ingest_local(candidate)

    video_id = extract_video_id(source)
    project_dir = PROJECTS_DIR / video_id
    project_dir.mkdir(parents=True, exist_ok=True)

    video_path = project_dir / "video.mp4"
    audio_path = project_dir / "audio.m4a"

    if not video_path.exists():
        subprocess.run(
            [
                "yt-dlp",
                "-f", "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]",
                "--merge-output-format", "mp4",
                "-o", str(video_path),
                source,
            ],
            check=True,
            stdout=sys.stderr if progress_to_stderr else None,
        )

    if not _has_valid_audio(audio_path):
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vn", "-c:a", "copy", str(audio_path),
            ],
            check=True,
        )

    return project_dir, video_path, audio_path