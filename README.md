# 🎬 Clipper

> Local-first automated vertical clip generator (9:16) for TikTok and YouTube Shorts.  
> No paid APIs. No cloud. Everything runs on your own machine.

---

## What it does

Clipper takes a YouTube URL or a local video file and produces short vertical clips
ready to publish. It ingests the source (downloading it only when it is a URL),
transcribes it with a local Whisper model, uses a local LLM to select the best
moments, and renders each clip to 9:16 with word-by-word animated subtitles —
entirely offline.

---

## Pipeline

```mermaid
flowchart TD
    A["🌐 Source\n(YouTube URL or local .mp4)"]
    B["1 · download\npython -m yt_dlp → video.mp4\nlocal file used in place\nFFmpeg → audio.m4a"]
    C["2 · transcribe\nfaster-whisper (CUDA / float16)\n→ transcript.json + words.json"]
    D["3 · analyze\nRMS peak detection (FFmpeg + NumPy)\nClip selection (Ollama qwen3.5-clips:latest)\n→ clips.json"]
    E["4 · render\nWebcam detection (OpenCV)\nWord-level .ass subtitles\nFFmpeg NVENC h264_nvenc\n→ clips/clip_01.mp4 …"]

    A --> B --> C --> D --> E
```

Each stage is **idempotent**: if its output artifact already exists
(`audio.m4a`, `transcript.json`, `clips.json` …) and parameters match, the stage
reuses the cache automatically on the next run, letting you resume from any point.

---

## Requirements

### Hardware (production)

| Component | Minimum |
|---|---|
| GPU | NVIDIA with CUDA and NVENC support (e.g. RTX 5070 Ti) |
| VRAM | 16 GB recommended (Whisper `large-v3-turbo` + `qwen3.5-clips:latest`) |
| RAM | 16 GB minimum, 32 GB recommended |
| OS | Windows 11 or Linux with up-to-date NVIDIA drivers |

### Software

| Tool | Purpose | Install |
|---|---|---|
| **Python 3.11+** | Runtime | [python.org](https://python.org) |
| **FFmpeg** with NVENC | Audio extraction and GPU rendering | [ffmpeg.org](https://ffmpeg.org) |
| **yt-dlp** | YouTube download | bundled in `requirements.txt` |
| **Ollama** + `qwen3.5-clips:latest` | Local LLM for clip selection | [ollama.com](https://ollama.com) |
| **CUDA Toolkit** | GPU acceleration (Whisper + FFmpeg) | [developer.nvidia.com](https://developer.nvidia.com/cuda-downloads) |

#### Configure the Ollama model

The default model in `src/config.py` is `qwen3.5-clips:latest`. You can override
it at runtime without editing source code using `CLIPPER_OLLAMA_MODEL`:

```bash
# Example: pull an upstream model and select it via env var
ollama pull qwen3.5:9b
CLIPPER_OLLAMA_MODEL=qwen3.5:9b python -m src.pipeline "<URL>"
```

```powershell
# Windows PowerShell
$env:CLIPPER_OLLAMA_MODEL = "qwen3.5:9b"
.\.venv\Scripts\python.exe -m src.pipeline "<URL>"
```

### Python dependencies

**Linux / macOS:**
```bash
# Production
pip install -r requirements.txt

# Development / testing
pip install -r requirements-dev.txt
```

**Windows PowerShell:**
```powershell
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -r requirements-dev.txt
```

| Package | Role |
|---|---|
| `yt-dlp` | YouTube download (invoked via `python -m yt_dlp`) |
| `faster-whisper` | CUDA-accelerated ASR transcription |
| `pydantic>=2.0,<3` | LLM response validation |
| `opencv-python-headless>=4.8,<5` | Webcam PiP detection (Haar cascades) |
| `numpy>=1.26,<3` | Audio RMS peak analysis |
| `pytest>=7.0` | Test suite |

---

## Quick start

### YouTube URL

**Linux / macOS:**
```bash
python -m src.pipeline "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

**Windows PowerShell:**
```powershell
.\.venv\Scripts\python.exe -m src.pipeline "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

### Local video file

**Linux / macOS:**
```bash
python -m src.pipeline /path/to/video.mp4
```

**Windows PowerShell:**
```powershell
.\.venv\Scripts\python.exe -m src.pipeline "C:\Videos\stream.mp4"
```

---

## CLI reference

| Argument / Flag | Values | Default | Description |
|---|---|---|---|
| `source` | URL or file path | _(required)_ | YouTube URL or local video file |
| `--layout` | `auto` `split` `standard` | `auto` | Vertical composition mode |
| `-p`, `--prompt` | text | `None` | Extract a specific clip by topic, word/timestamp anchor, or explicit time range (automatically forces re-analysis; topic results are capped at 120 s) |
| `--force-analyze` | — | off | Re-run Ollama even if `clips.json` already exists |
| `--only-render` | — | off | Skip transcription and analysis; reuse existing `clips.json` and `words.json` |
| `--min-score` | `1–10` | `7` | Minimum viral score required to keep a clip in automatic mode |
| `--max-clips` | `>= 1` | `None` (unlimited) | Optional maximum number of clips to render (highest-scoring first) |
| `--json-progress` | — | off | Emit machine-readable progress as JSON Lines on stdout for GUI integrations |

### `--json-progress`

With `--json-progress` every line written to **stdout** is a self-contained ASCII-safe
JSON object. Human-readable logs and external tool stdout (`yt-dlp`, `ffmpeg`) are
redirected to **stderr**, so the stdout stream is safe to parse line by line from
another process (such as a Tauri GUI wrapper).

```json
{"stage": "download", "status": "completed", "percent": 100, "message": "Download completed", "data": {"project_dir": "/path/to/proyectos/dQw4w9WgXcQ", "project_id": "dQw4w9WgXcQ", "cached": false}}
{"stage": "transcribe", "status": "progress", "percent": 50, "message": "Transcribed 30s/60s", "data": {"seconds": 30.0, "total_seconds": 60.0}}
{"stage": "analyze", "status": "progress", "percent": 50, "message": "Analyzed chunk 2/4", "data": {"current_chunk": 2, "total_chunks": 4}}
{"stage": "render", "status": "progress", "percent": 50, "message": "Rendered clip 1/2", "data": {"current_clip": 1, "total_clips": 2, "path": "/path/to/clips/clip_01.mp4", "title": "Best moment", "start": 10.0, "end": 45.0}}
```

| Field | Description |
|---|---|
| `stage` | `download`, `transcribe`, `analyze`, `render`, `done`, or the failing/cancelled stage |
| `status` | `started`, `progress`, `completed`, `cancelled`, or `error` |
| `percent` | Overall progress for the stage, clamped to `0–100` |
| `message` | Human-readable description of the event |
| `data` | Stage-specific payload (`project_dir` / `project_id` / `cached` on `download` completed; `seconds` / `total_seconds` and `cached` on `transcribe`; `current_chunk` / `total_chunks` and `cached` on `analyze`; `current_clip` / `total_clips` / `path` / `title` / `start` / `end` on `render` progress; `clips` / `project_dir` on `done`) |

### `--layout` modes

| Value | Behaviour |
|---|---|
| `auto` | Detects webcam PiP automatically. Webcam found → `split`; not found → `standard` |
| `split` | Split screen: webcam panel on top (960 px), gameplay / content on the bottom (960 px); falls back to `standard` if no webcam is detected |
| `standard` | Downscaled 1/4-resolution blurred background (`gblur sigma=6`, upscaled bilinear) with the video centred on top |

---

## Examples

### Full pipeline — automatic layout

**Linux:**
```bash
python -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --layout auto
```

**Windows:**
```powershell
.\.venv\Scripts\python.exe -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --layout auto
```

### Filter by quality and cap output count

**Linux:**
```bash
python -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --min-score 8 --max-clips 5
```

**Windows:**
```powershell
.\.venv\Scripts\python.exe -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --min-score 8 --max-clips 5
```

### Force split-screen (streamer with visible webcam)

**Linux:**
```bash
python -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --layout split
```

**Windows:**
```powershell
.\.venv\Scripts\python.exe -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --layout split
```

### Re-run Ollama analysis, reuse existing transcript

Useful when you want to tweak the prompt or swap the model without re-transcribing.

**Linux:**
```bash
python -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --force-analyze
```

**Windows:**
```powershell
.\.venv\Scripts\python.exe -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --force-analyze
```

### Fast re-render from cached data (`--only-render`)

Re-renders all clips using the existing `clips.json` and `words.json`.
Ideal for iterating on subtitle design or layout without waiting for the LLM.

> [!IMPORTANT]
> `--only-render` requires a prior full pipeline run so that `clips.json` and
> `words.json` are present under `proyectos/<ID>/`.

**Linux:**
```bash
python -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --only-render
python -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --only-render --layout split
```

**Windows:**
```powershell
.\.venv\Scripts\python.exe -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --only-render
.\.venv\Scripts\python.exe -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --only-render --layout split
```

### Local file with standard layout

Local files are analysed in place — the source video is never copied into
`proyectos/`, only the extracted audio and the generated artifacts are written
there.

**Linux:**
```bash
python -m src.pipeline /home/user/videos/stream.mp4 --layout standard
```

**Windows:**
```powershell
.\.venv\Scripts\python.exe -m src.pipeline "C:\Videos\stream.mp4" --layout standard
```

### Extract a specific clip (`--prompt` / `-p`)

Supports explicit time ranges (bypassing Ollama) as well as topic or word/timestamp instructions:

**Linux:**
```bash
# Direct time range (bypasses Ollama)
python -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --prompt "0:00 al 0:13"

# Topic-guided extraction on a local file
python -m src.pipeline /home/user/videos/stream.mp4 -p "toda la conversación de macarrones"

# Word and timestamp anchor
python -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" -p "desde la palabra X del segundo 4 hasta la palabra Y del segundo 90"
```

**Windows:**
```powershell
.\.venv\Scripts\python.exe -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --prompt "0:00 al 0:13"
.\.venv\Scripts\python.exe -m src.pipeline "C:\Videos\stream.mp4" -p "toda la conversación de macarrones"
```

In topic/word mode the LLM may occasionally hallucinate very long ranges; any
result longer than **120 s** is discarded before rendering. Explicit time
ranges (`"0:00 al 0:13"`) bypass Ollama entirely and are not capped.

### Progress output for GUI integrations (`--json-progress`)

**Linux:**
```bash
python -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --json-progress
```

**Windows:**
```powershell
.\.venv\Scripts\python.exe -m src.pipeline "https://youtu.be/dQw4w9WgXcQ" --json-progress
```

---

## Module breakdown (`src/`)

```
src/
├── config.py       — Central Settings dataclass and CLIPPER_* env overrides
├── process.py      — Cancellable subprocess registry and atomic file writes
├── download.py     — Video download and local file ingestion
├── transcribe.py   — ASR transcription with Whisper (lazy-loaded)
├── analyze.py      — Streaming audio peak detection + LLM clip selection
├── vision.py       — Webcam PiP detection (OpenCV, lazy-loaded)
├── render.py       — .ass subtitle generation and FFmpeg NVENC rendering
└── pipeline.py     — Library runner (ProgressEvent) and CLI entry point
```

### `config.py` — Central settings

All tunable parameters live in the frozen `Settings` dataclass (`settings = Settings.from_env()`)
with backward-compatible module-level constants and `CLIPPER_*` environment overrides:

| Constant | Env var | Default | Description |
|---|---|---|---|
| `PROJECTS_DIR` | `CLIPPER_PROJECTS_DIR` | `proyectos/` | Root directory for all cached artifacts |
| `WHISPER_MODEL` | `CLIPPER_WHISPER_MODEL` | `large-v3-turbo` | Whisper ASR model |
| `WHISPER_DEVICE` | `CLIPPER_WHISPER_DEVICE` | `cuda` | Inference backend |
| `WHISPER_COMPUTE_TYPE` | `CLIPPER_WHISPER_COMPUTE_TYPE` | `float16` | Compute precision |
| `OLLAMA_URL` | `CLIPPER_OLLAMA_URL` | `http://localhost:11434/api/chat` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `CLIPPER_OLLAMA_MODEL` | `qwen3.5-clips:latest` | Local LLM for clip selection |
| `OLLAMA_NUM_CTX` | `CLIPPER_OLLAMA_NUM_CTX` | `8192` | Context window (tokens) |
| `OLLAMA_TEMPERATURE` | `CLIPPER_OLLAMA_TEMPERATURE` | `0.2` | Sampling temperature (low = deterministic) |
| `DEFAULT_MIN_SCORE` | `CLIPPER_DEFAULT_MIN_SCORE` | `7` | Default minimum viral score (1–10) |
| `DEFAULT_MAX_CLIPS` | `CLIPPER_DEFAULT_MAX_CLIPS` | `None` | Default max clips (`None` = unlimited) |
| `OUT_WIDTH / OUT_HEIGHT` | `CLIPPER_OUT_WIDTH` / `CLIPPER_OUT_HEIGHT` | `1080 × 1920` | Vertical 9:16 canvas |
| `NVENC_CODEC` | `CLIPPER_NVENC_CODEC` | `h264_nvenc` | GPU video encoder |
| `NVENC_PRESET` | `CLIPPER_NVENC_PRESET` | `p4` | NVENC preset (speed / quality balance) |
| `NVENC_CQ` | `CLIPPER_NVENC_CQ` | `19` | Constant quality (lower = higher quality) |
| `AUDIO_LOUDNORM` | `CLIPPER_AUDIO_LOUDNORM` | `loudnorm=I=-14…` | EBU R128 audio normalisation |

### `download.py` — Download and ingestion

- **YouTube URL:** invokes `[sys.executable, "-m", "yt_dlp", ...]` to fetch the
  best video ≤ 1080p as MP4 atomically, then extracts audio to `audio.m4a` via
  FFmpeg stream copy (with automatic AAC 192k re-encode fallback when stream copy
  produces an empty file).
- **Local file:** used **in place** — the original path is returned as the video
  source and nothing is copied into `proyectos/`. Only the audio track is
  extracted to `audio.m4a`, and `source_meta.json` invalidates stale caches when
  the local file size or modification time changes.
- Project ID comes from the YouTube video ID (`dQw4w9WgXcQ`, including `/shorts/`,
  `/live/`, and `/embed/` URLs) or a deterministic hash for local files
  (`local_<stem>_<sha1[:8]>`, computed from the resolved absolute path).

### `transcribe.py` — ASR transcription

- Uses **faster-whisper** (`large-v3-turbo`, CUDA, float16), imported lazily on
  the first non-cached transcription so `--help` and `--only-render` start fast.
- Streams segment progress callbacks and explicitly releases VRAM after finishing.
- Writes two artifacts atomically to `proyectos/<ID>/`:
  - `transcript.json` — segments with `start`, `end`, `text`.
  - `words.json` — word-level timestamps used for subtitle rendering.

### `analyze.py` — Peak detection and LLM clip selection

Two phases running together:

1. **Streaming audio RMS peak detection:** downsamples the audio to 8 kHz mono
   with FFmpeg, streams 5-second PCM blocks in O(1) RAM with NumPy, and picks
   the top `max(10, windows // 30)` highest-energy windows. Matching segments are
   annotated as `[Energía alta en voz/risas]` in the transcript sent to the LLM.

2. **Ollama clip selection (`qwen3.5-clips:latest`):** sends the annotated
   transcript with `think: false` and structured JSON schema validation
   (`ClipSelection`), keeping the model loaded across chunks (`keep_alive: "5m"`)
   and unloading it (`keep_alive: 0`) after the last chunk.

   **Chunking (long videos):** a single request would exceed `num_ctx` (8192),
   so the transcript is split into overlapping chunks:
   - Target size: **10 min (`600 s`)** or **9,000 characters** per chunk
     (whichever hits first).
   - **120 s of overlap** between consecutive chunks (with a 50% minimum forward
     stride on dense transcripts), so no clip is lost at a seam.
   - Cuts are placed at the **largest silence gap** among the last 10 segments,
     so a chunk never starts or ends mid-segment.

   Each chunk is queried independently (up to 3 clips per chunk; empty `[]`
   chunks are allowed). Clips touching a chunk seam are flagged and lose priority
   to complete interior duplicates within 1 `viral_score` point during
   deduplication.

   Filters applied in automatic mode:
   - `is_self_contained == True`
   - `viral_score >= --min-score` (default `7`)
   - Post-snap duration between **15 s** and **120 s**
   - Overlap deduplication (> 30% of the shorter clip's duration, preferring
     interior clips over boundary-truncated clips within 1 score point)
   - Optional `--max-clips` cap (unlimited by default, ranked by `viral_score`)

   Timestamps are anchored to real words in `words.json` and snapped to natural
   pause or sentence boundaries using O(log N) `bisect` lookups.

   Output: `proyectos/<ID>/clips.json` and `proyectos/<ID>/clips_meta.json`.

### `vision.py` — Webcam PiP detection

- Detects a streamer's face overlay using OpenCV **Haar cascades** (lazily imported).
- Samples 7 frames evenly distributed across the clip segment.
- Vetoes full-screen speakers (central/large faces in ≥ 3 frames) and rejects
  static background faces/posters using inter-frame motion checks.
- A detection counts as a valid PiP only when the face is small (4–22% of frame
  width) and positioned in an edge zone (outer **25%** horizontally or vertically).
- Returns a `WebcamBox` with even-numbered coordinates (required by NVENC)
  or `None` if fewer than 3 consistent moving detections are found.

### `render.py` — Vertical rendering

Two steps per clip:

1. **`.ass` subtitle generation** (written to `proyectos/<ID>/subtitles/`):
   - Words are sliced in O(log N) via `bisect` and grouped dynamically (up to
     3 words / 24 characters, splitting on pauses and sentence punctuation).
   - The active word is highlighted in **electric yellow** (`&H0000FFFF&`) at
     115% scale; the others stay white.
   - If a title is provided, it appears for the first 3.2 s using the
     `HookTitle` style (top-centre, opaque background).

2. **FFmpeg `filter_complex` composition:**

   | Mode | Pipeline |
   |---|---|
   | **split** (webcam found) | `crop` webcam → `scale` 1080×960 `[cam]` · 9:8 crop → `scale` 1080×960 `[game]` · `vstack` · burn `.ass` |
   | **standard** (no webcam) | 1/4-res `scale` + `crop` → `gblur=sigma=6` → bilinear upscale `[bg]` · `scale` `[fg]` · `overlay` centered · burn `.ass` |

   GPU encoding: `h264_nvenc` preset `p4`, VBR (`-rc vbr -b:v 0 -cq 19`),
   `yuv420p`, AAC audio at 192 kbps, EBU R128 loudness normalisation (−14 LUFS),
   `-movflags +faststart`.

### `pipeline.py` — Runner and CLI entry point

Orchestrates all four stages via `run_pipeline(..., on_event=...)` emitting
typed `ProgressEvent` instances, while `main()` adapts events to human-readable
CLI output or `--json-progress` JSON Lines and exposes `--layout`, `--prompt`,
`--force-analyze`, `--only-render`, `--min-score`, `--max-clips`, and
`--json-progress`.

---

## Cached artifacts (`proyectos/<ID>/`)

```
proyectos/
└── <video-id>/              ← YouTube video ID or local_<stem>_<hash>
    ├── source_meta.json     ← Local source fingerprint (local files only)
    ├── video.mp4            ← Downloaded source (YouTube only; local files stay in place)
    ├── audio.m4a            ← Extracted audio (stream copy or AAC fallback)
    ├── transcript.json      ← Transcription segments
    ├── words.json           ← Word-level timestamps
    ├── clips.json           ← LLM-selected clips
    ├── clips_meta.json      ← Analysis parameters & model fingerprint
    ├── subtitles/
    │   ├── clip_01.ass      ← Subtitle file for clip 1
    │   └── clip_02.ass
    └── clips/
        ├── clip_01.mp4      ← Rendered vertical clip
        └── clip_02.mp4
```

> [!NOTE]
> For local sources there is no `video.mp4` inside the project directory — the
> original file is read directly from its own path. `proyectos/` is excluded
> from version control. The cached artifacts let you resume the pipeline from
> any stage without re-downloading or re-transcribing.

---

## Testing

The test suite is designed to run **fully offline** — no GPU, no Ollama, no
real FFmpeg. All external dependencies are patched with `unittest.mock`.

### Run all tests

**Linux / macOS:**
```bash
python -m pytest
```

**Windows PowerShell:**
```powershell
.\.venv\Scripts\pytest.exe
```

### Quick syntax check

**Linux / macOS:**
```bash
python -m py_compile src/config.py src/process.py src/download.py \
    src/transcribe.py src/analyze.py src/vision.py src/render.py src/pipeline.py
```

**Windows PowerShell:**
```powershell
.\.venv\Scripts\python.exe -m py_compile src/config.py src/process.py src/download.py `
    src/transcribe.py src/analyze.py src/vision.py src/render.py src/pipeline.py
```

### Test coverage overview

| Test file | Covers |
|---|---|
| `test_config.py` | `Settings` defaults, `CLIPPER_*` env overrides, constant aliases |
| `test_process.py` | Cancellable subprocess registry, escalation to kill, atomic writes |
| `test_download.py` | `extract_video_id`, `sys.executable -m yt_dlp`, local ingestion, cache invalidation, AAC fallback |
| `test_transcribe.py` | Windows CUDA DLL registration, cache hits, progress callbacks, lazy import |
| `test_analyze.py` | Streaming audio peaks, `bisect` anchoring/snapping, filtering, deduplication, Ollama retries & errors |
| `test_vision.py` | Webcam PiP detection, fullscreen veto, static motion filter, even bounds |
| `test_render.py` | `.ass` generation, escaping, `bisect` slicing, FFmpeg NVENC command & layouts |
| `test_pipeline.py` | `ProgressEvent` callback, `--only-render`, `--prompt`, `--min-score`/`--max-clips`, `--json-progress`, cancellation & error exits |

### `pytest.ini`

```ini
[pytest]
pythonpath = .
testpaths = tests
```

---

## Advanced configuration

### Override via environment variables

Any setting in `Settings` can be overridden via a `CLIPPER_*` environment variable:

```bash
export CLIPPER_OLLAMA_MODEL="qwen3.5:9b"
export CLIPPER_WHISPER_MODEL="medium"
export CLIPPER_NVENC_CQ="21"
```

### Or edit defaults in `src/config.py`

```python
ollama_model: str = "qwen3.5-clips:latest"  # any model available in Ollama
whisper_model: str = "large-v3-turbo"       # or "medium", "small", etc.
nvenc_preset: str = "p4"                    # p1 (fastest) … p7 (best quality)
nvenc_cq: str = "19"                        # 0 = lossless, 51 = worst quality
```

---

## Desktop GUI (Clipper Studio)

Clipper includes a Tauri v2 + React desktop GUI (`ui/` + `src-tauri/`).

```powershell
# Start Clipper Studio in development mode (installs ui/ deps if missing)
.\dev.ps1
```

To build the frontend bundle or check the Rust backend manually:

```powershell
npm --prefix ui run build
cargo check --manifest-path src-tauri/Cargo.toml
```

---

## License

Personal / internal use. Contact the author before redistributing.
