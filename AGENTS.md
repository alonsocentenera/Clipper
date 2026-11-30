# AGENTS.md - Clipper

## Project Overview
Local-first automated vertical video generator (9:16 for TikTok/Shorts) built with Python. Pipeline: `yt-dlp` -> `faster-whisper` -> `Ollama` + audio peaks -> `OpenCV` webcam detection -> `FFmpeg` (NVENC).

## Target Environment
- **OS & Hardware:** Windows 11, AMD Ryzen 7 7800X3D, NVIDIA RTX 5070 Ti (16GB VRAM), 32GB RAM.
- **Defaults:** Always preserve `cuda`, `float16`, and `h264_nvenc` unless explicitly asked otherwise.

## Architecture
- `src/config.py`: Central settings (paths, Whisper/Ollama models, NVENC presets, canvas dimensions).
- `src/download.py`: YouTube download (`yt-dlp`) and audio extraction (`ffmpeg`).
- `src/transcribe.py`: Word-level transcription via `faster-whisper` (`CUDA` / `float16`).
- `src/analyze.py`: Audio RMS peak detection (`FFmpeg` + `NumPy`) + structured LLM clip selection (`Ollama` + `Pydantic`).
- `src/vision.py`: Streamer PiP webcam detection (`OpenCV` Haar cascades) returning even-dimension `WebcamBox` coords.
- `src/render.py`: Dynamic `.ass` subtitle generation and `FFmpeg` `filter_complex` rendering (split-screen or blurred background).
- `src/pipeline.py`: CLI entrypoint orchestrating all 4 stages.

## Common Commands (Windows PowerShell)
- **Install dependencies:** `.\.venv\Scripts\pip.exe install -r requirements.txt`
- **Run pipeline (auto layout):** `.\.venv\Scripts\python.exe -m src.pipeline "<YOUTUBE_URL>" --layout auto`
- **Force LLM re-analysis:** `.\.venv\Scripts\python.exe -m src.pipeline "<YOUTUBE_URL>" --force-analyze`
- **Quick syntax check:** `.\.venv\Scripts\python.exe -m py_compile src/*.py`
- **Run tests:** `.\.venv\Scripts\pytest.exe`

## Rules & Constraints
- **Language:** Code, identifiers, docstrings, comments, and commits in English; user-facing LLM prompts in `src/analyze.py` in Spanish.
- **Do not touch or commit:** `proyectos/`, `.venv/`, media files (`*.mp4`, `*.m4a`), `.env`, or local agent cache folders (`.opencode/`, `.antigravity/`, `.gemini/`).
- **Minimal changes:** Keep edits focused on the requested task; do not refactor unrelated modules.

## Skills (Read on Demand)
Before performing these tasks, read the corresponding `SKILL.md`:
- **Git commits:** `.agents/skills/git-conventional-commits/SKILL.md`
- **Writing or reviewing Python:** `.agents/skills/clean-code-comments/SKILL.md`
- **Editing FFmpeg, OpenCV, or ASS rendering:** `.agents/skills/ffmpeg-nvenc-render/SKILL.md`