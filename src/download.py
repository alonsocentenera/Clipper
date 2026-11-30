from pathlib import Path
import re
import subprocess
from src.config import PROJECTS_DIR


def extract_video_id(url: str) -> str:
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url)
    return match.group(1) if match else "video_local"


def download_media(url: str) -> tuple[Path, Path, Path]:
    video_id = extract_video_id(url)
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
                url,
            ],
            check=True,
        )

    if not audio_path.exists():
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vn", "-c:a", "copy", str(audio_path),
            ],
            check=True,
        )

    return project_dir, video_path, audio_path