from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
from src.config import PROJECTS_DIR
from src.process import atomic_write_text, run_cancellable


def _is_url(source: str) -> bool:
    return bool(re.match(r"^https?://", source.strip(), re.IGNORECASE))


def extract_video_id(url: str) -> str:
    """Extract an 11-char YouTube video ID, hash other URLs, or fall back to 'video_local'."""
    match = re.search(r"(?:v=|youtu\.be/|shorts/|live/|embed/)([A-Za-z0-9_-]{11})", url)
    if match:
        return match.group(1)
    if _is_url(url):
        digest = hashlib.sha1(url.strip().encode("utf-8")).hexdigest()[:10]
        return f"url_{digest}"
    return "video_local"


MIN_AUDIO_BYTES = 1024


def _has_valid_audio(audio_path: Path) -> bool:
    return audio_path.exists() and audio_path.stat().st_size >= MIN_AUDIO_BYTES


def _extract_audio(
    video_path: Path,
    audio_path: Path,
    progress_to_stderr: bool = False,
) -> None:
    """Extract audio atomically, falling back to AAC re-encoding when stream copy yields no data.

    Some containers (e.g. older OBS MKV recordings) report an audio stream that
    FFmpeg cannot copy into M4A, exiting 0 while leaving an empty file.
    """
    tmp_audio = audio_path.with_name(f"{audio_path.stem}.tmp{audio_path.suffix}")
    stdout_target = sys.stderr if progress_to_stderr else None
    try:
        try:
            run_cancellable(
                [
                    "ffmpeg", "-y", "-i", str(video_path),
                    "-vn", "-c:a", "copy", str(tmp_audio),
                ],
                check=True,
                stdout=stdout_target,
            )
        except subprocess.CalledProcessError:
            pass

        if not _has_valid_audio(tmp_audio):
            try:
                run_cancellable(
                    [
                        "ffmpeg", "-y", "-i", str(video_path),
                        "-vn", "-c:a", "aac", "-b:a", "192k", str(tmp_audio),
                    ],
                    check=True,
                    stdout=stdout_target,
                )
            except subprocess.CalledProcessError:
                pass

        if not _has_valid_audio(tmp_audio):
            audio_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"No audio could be extracted from '{video_path}': FFmpeg produced an "
                f"empty or missing audio file at '{audio_path}'. The source may be "
                "silent or contain an unsupported audio stream."
            )
        os.replace(tmp_audio, audio_path)
    except BaseException:
        tmp_audio.unlink(missing_ok=True)
        raise


def _local_project_id(file_path: Path) -> str:
    """Build a deterministic project ID for a local file: local_<stem>_<sha1[:8]>.

    The stem is lowercased, stripped to alphanumerics, and capped at 40 chars so
    paths stay safe under Windows MAX_PATH. The sha1 digest is computed from the
    resolved absolute path, not the file contents, so it is fast and stable.
    """
    stem = re.sub(r"[^a-z0-9]+", "_", file_path.stem.lower()).strip("_")
    stem = stem[:40].rstrip("_") or "video"
    digest = hashlib.sha1(str(file_path.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"local_{stem}_{digest}"


def _source_meta(video_path: Path) -> dict[str, object]:
    st = video_path.stat()
    return {
        "path": str(video_path),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }


def _source_meta_matches(project_dir: Path, video_path: Path) -> bool:
    meta_path = project_dir / "source_meta.json"
    if not meta_path.exists():
        return False
    try:
        previous_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return previous_meta == _source_meta(video_path)


def _sync_local_source_meta(project_dir: Path, video_path: Path) -> None:
    current_meta = _source_meta(video_path)
    meta_path = project_dir / "source_meta.json"
    if meta_path.exists() and not _source_meta_matches(project_dir, video_path):
        for stale_name in (
            "audio.m4a",
            "transcript.json",
            "words.json",
            "clips.json",
            "clips_meta.json",
        ):
            (project_dir / stale_name).unlink(missing_ok=True)
    atomic_write_text(meta_path, json.dumps(current_meta, ensure_ascii=False, indent=2))


def is_download_cached(source: str, extract_audio: bool = True) -> bool:
    """Return True when the download/ingestion artifacts for source are already cached."""
    if not _is_url(source):
        candidate = Path(source)
        if not candidate.is_file():
            return False
        video_path = candidate.resolve()
        project_dir = PROJECTS_DIR / _local_project_id(video_path)
        if not _source_meta_matches(project_dir, video_path):
            return False
        if not extract_audio:
            return True
        return _has_valid_audio(project_dir / "audio.m4a")

    project_dir = PROJECTS_DIR / extract_video_id(source)
    video_path = project_dir / "video.mp4"
    has_video = video_path.exists() and video_path.stat().st_size > 0
    if not has_video:
        return False
    if not extract_audio:
        return True
    return _has_valid_audio(project_dir / "audio.m4a")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _read_project_metadata(project_dir: Path) -> dict[str, object]:
    meta_path = project_dir / "project.json"
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_project_metadata(
    project_dir: Path,
    *,
    source: str,
    title: str | None = None,
    source_type: str | None = None,
) -> Path:
    """Persist atomic project.json metadata, preserving existing title when not provided."""
    project_dir.mkdir(parents=True, exist_ok=True)
    existing = _read_project_metadata(project_dir)

    resolved_type = source_type or ("youtube" if _is_url(source) else "local")
    cleaned_title = title.strip() if isinstance(title, str) and title.strip() else None
    existing_title = (
        existing.get("title").strip()
        if isinstance(existing.get("title"), str) and existing.get("title").strip()
        else None
    )

    if cleaned_title:
        resolved_title = cleaned_title
    elif existing_title:
        resolved_title = existing_title
    elif resolved_type == "local" and source.strip():
        resolved_title = Path(source).stem or project_dir.name
    else:
        resolved_title = project_dir.name

    raw_source = source.strip()
    if resolved_type == "local" and raw_source:
        candidate = Path(raw_source)
        if candidate.is_file():
            raw_source = str(candidate.resolve())

    existing_source = (
        existing.get("source").strip()
        if isinstance(existing.get("source"), str) and existing.get("source").strip()
        else None
    )
    resolved_source = raw_source or existing_source or ""

    payload = {
        "id": project_dir.name,
        "title": resolved_title,
        "source": resolved_source,
        "source_type": resolved_type,
        "updated_at": _utc_now_iso(),
    }
    meta_path = project_dir / "project.json"
    atomic_write_text(meta_path, json.dumps(payload, ensure_ascii=False, indent=2))
    return meta_path


def _read_printed_title(title_file: Path) -> str | None:
    if not title_file.is_file():
        return None
    try:
        for line in title_file.read_text(encoding="utf-8", errors="replace").splitlines():
            cleaned = line.strip()
            if cleaned and cleaned.upper() != "NA":
                return cleaned
    except OSError:
        return None
    return None


def _ingest_local(
    source: Path,
    progress_to_stderr: bool = False,
    extract_audio: bool = True,
) -> tuple[Path, Path, Path]:
    video_path = source.resolve()
    project_id = _local_project_id(video_path)
    project_dir = PROJECTS_DIR / project_id
    project_dir.mkdir(parents=True, exist_ok=True)

    _sync_local_source_meta(project_dir, video_path)
    write_project_metadata(
        project_dir,
        source=str(video_path),
        title=video_path.stem,
        source_type="local",
    )
    audio_path = project_dir / "audio.m4a"

    if extract_audio and not _has_valid_audio(audio_path):
        _extract_audio(video_path, audio_path, progress_to_stderr=progress_to_stderr)

    return project_dir, video_path, audio_path


def download_media(
    source: str,
    progress_to_stderr: bool = False,
    extract_audio: bool = True,
) -> tuple[Path, Path, Path]:
    """Download or ingest a video from a YouTube URL or a local file path.

    When ``progress_to_stderr`` is set, external tool stdout is redirected to stderr
    so machine-readable progress emitted on stdout by callers stays parseable.
    """
    if not _is_url(source):
        candidate = Path(source)
        if not candidate.is_file():
            raise FileNotFoundError(f"Local video file not found: {source}")
        return _ingest_local(
            candidate,
            progress_to_stderr=progress_to_stderr,
            extract_audio=extract_audio,
        )

    video_id = extract_video_id(source)
    project_dir = PROJECTS_DIR / video_id
    project_dir.mkdir(parents=True, exist_ok=True)

    video_path = project_dir / "video.mp4"
    audio_path = project_dir / "audio.m4a"
    stdout_target = sys.stderr if progress_to_stderr else None
    fetched_title: str | None = None

    if not (video_path.exists() and video_path.stat().st_size > 0):
        tmp_video = project_dir / "video.tmp.mp4"
        tmp_title = project_dir / "title.tmp.txt"
        tmp_title.unlink(missing_ok=True)
        try:
            # Escape '%' so yt-dlp does not treat literal '%' in paths as output template tokens.
            safe_title_file = str(tmp_title).replace("%", "%%")
            # Invoke via sys.executable so direct .venv\Scripts\python.exe runs work without venv activation.
            run_cancellable(
                [
                    sys.executable, "-m", "yt_dlp",
                    "-f", "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]",
                    "--merge-output-format", "mp4",
                    "--no-simulate",
                    "--print-to-file", "%(title)s", safe_title_file,
                    "-o", str(tmp_video),
                    source,
                ],
                check=True,
                stdout=stdout_target,
            )
            if not (tmp_video.exists() and tmp_video.stat().st_size > 0):
                raise RuntimeError(f"yt-dlp did not produce a valid video file for '{source}'.")
            fetched_title = _read_printed_title(tmp_title)
            os.replace(tmp_video, video_path)
        except BaseException:
            tmp_video.unlink(missing_ok=True)
            raise
        finally:
            tmp_title.unlink(missing_ok=True)

    write_project_metadata(
        project_dir,
        source=source,
        title=fetched_title,
        source_type="youtube",
    )

    if extract_audio and not _has_valid_audio(audio_path):
        _extract_audio(video_path, audio_path, progress_to_stderr=progress_to_stderr)

    return project_dir, video_path, audio_path