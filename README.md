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
    B["1 · download\nyt-dlp → video.mp4\nlocal file used in place\nFFmpeg → audio.m4a"]
    C["2 · transcribe\nfaster-whisper (CUDA / float16)\n→ transcript.json + words.json"]
    D["3 · analyze\nRMS peak detection (FFmpeg + NumPy)\nClip selection (Ollama gemma3:27b)\n→ clips.json"]
    E["4 · render\nWebcam detection (OpenCV)\nWord-level .ass subtitles\nFFmpeg NVENC h264_nvenc\n→ clips/clip_01.mp4 …"]

    A --> B --> C --> D --> E
```

Each stage is **idempotent**: if its output artifact already exists
(`audio.m4a`, `transcript.json`, `clips.json` …) the stage is skipped
automatically on the next run, letting you resume from any point.

---

## Requirements

### Hardware (production)

| Component | Minimum |
|---|---|
| GPU | NVIDIA with CUDA and NVENC support (e.g. RTX 5070 Ti) |
| VRAM | 16 GB recommended (Whisper large-v3-turbo + gemma3:27b) |
| RAM | 16 GB minimum, 32 GB recommended |
| OS | Windows 11 or Linux with up-to-date NVIDIA drivers |

### Software

| Tool | Purpose | Install |
|---|---|---|
| **Python 3.11+** | Runtime | [python.org](https://python.org) |
| **FFmpeg** with NVENC | Audio extraction and GPU rendering | [ffmpeg.org](https://ffmpeg.org) |
| **yt-dlp** | YouTube download | bundled in `requirements.txt` |
| **Ollama** + `gemma3:27b` | Local LLM for clip selection | [ollama.com](https://ollama.com) |
| **CUDA Toolkit** | GPU acceleration (Whisper + FFmpeg) | [developer.nvidia.com](https://developer.nvidia.com/cuda-downloads) |

#### Pull the Ollama model

```bash
ollama pull gemma3:27b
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
| `yt-dlp` | YouTube download |
| `faster-whisper` | CUDA-accelerated ASR transcription |
| `pydantic>=2.0` | LLM response validation |
| `opencv-python-headless` | Webcam PiP detection (Haar cascades) |
| `numpy` | Audio RMS peak analysis |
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
| `source` | URL or file path | _(required)_ | YouTube URL or local `.mp4` file |
| `--layout` | `auto` `split` `standard` | `auto` | Vertical composition mode |
| `-p`, `--prompt` | text | `None` | Extract a specific clip by topic, word/timestamp anchor, or explicit time range (automatically forces re-analysis; topic results are capped at 120 s) |
| `--force-analyze` | — | off | Re-run Ollama even if `clips.json` already exists |
| `--only-render` | — | off | Skip download, transcription, and analysis; reuse existing `clips.json` and `words.json` |
| `--json-progress` | — | off | Emit machine-readable progress as JSON Lines on stdout for GUI integrations |

### `--json-progress`

With `--json-progress` every line written to **stdout** is a self-contained JSON
object. Human-readable logs go to **stderr**, and yt-dlp's stdout is redirected
there too, so the stream is safe to parse line by line from another process.

```json
{"stage": "analyze", "status": "progress", "percent": 50, "message": "Analyzed chunk 2/4", "data": {"current_chunk": 2, "total_chunks": 4}}
```

| Field | Description |
|---|---|
| `stage` | `download`, `transcribe`, `analyze`, `render`, `done`, or the failing stage |
| `status` | `started`, `progress`, `completed`, or `error` |
| `percent` | Overall progress for the stage, clamped to `0–100` |
| `message` | Human-readable description of the event |
| `data` | Stage-specific payload (e.g. `current_chunk` / `total_chunks`, `current_clip` / `total_clips`, final `clips` list) |

### `--layout` modes

| Value | Behaviour |
|---|---|
| `auto` | Detects webcam PiP automatically. Webcam found → `split`; not found → `standard` |
| `split` | Split screen: webcam panel on top (960 px), gameplay / content on the bottom (960 px) |
| `standard` | Blurred background (`gblur sigma=25`) with the video centred on top |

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
├── config.py       — Central settings
├── download.py     — Video download and local file ingestion
├── transcribe.py   — ASR transcription with Whisper
├── analyze.py      — Audio peak detection + LLM clip selection
├── vision.py       — Webcam PiP detection (OpenCV)
├── render.py       — .ass subtitle generation and FFmpeg rendering
└── pipeline.py     — CLI entry point
```

### `config.py` — Central settings

Single source of truth for every tunable constant:

| Constant | Value | Description |
|---|---|---|
| `PROJECTS_DIR` | `proyectos/` | Root directory for all cached artifacts |
| `WHISPER_MODEL` | `large-v3-turbo` | Whisper ASR model |
| `WHISPER_DEVICE` | `cuda` | Inference backend |
| `WHISPER_COMPUTE_TYPE` | `float16` | Compute precision |
| `OLLAMA_MODEL` | `gemma3:27b` | Local LLM for clip selection |
| `OLLAMA_NUM_CTX` | `8192` | Context window (tokens) |
| `OLLAMA_TEMPERATURE` | `0.2` | Sampling temperature (low = deterministic) |
| `OUT_WIDTH / OUT_HEIGHT` | `1080 × 1920` | Vertical 9:16 canvas |
| `NVENC_CODEC` | `h264_nvenc` | GPU video encoder |
| `NVENC_PRESET` | `p4` | NVENC preset (speed / quality balance) |
| `NVENC_CQ` | `19` | Constant quality (lower = higher quality) |
| `AUDIO_LOUDNORM` | `loudnorm=I=-14…` | EBU R128 audio normalisation |

### `download.py` — Download and ingestion

- **YouTube URL:** calls `yt-dlp` to fetch the best video ≤ 1080p as MP4,
  then extracts audio to `audio.m4a` via FFmpeg stream copy (no re-encode).
- **Local file:** used **in place** — the original path is returned as the video
  source and nothing is copied into `proyectos/`. Only the audio track is
  extracted to `audio.m4a`.
- Project ID comes from the YouTube video ID (`dQw4w9WgXcQ`) or a deterministic
  hash for local files (`local_<stem>_<sha1[:8]>`, computed from the absolute
  path).
- **Idempotent:** skips the download if `video.mp4` already exists (URLs) and
  the audio extraction if `audio.m4a` already exists.

### `transcribe.py` — ASR transcription

- Uses **faster-whisper** (`large-v3-turbo`, CUDA, float16).
- Writes two artifacts to `proyectos/<ID>/`:
  - `transcript.json` — segments with `start`, `end`, `text`.
  - `words.json` — word-level timestamps used for subtitle rendering.

### `analyze.py` — Peak detection and LLM clip selection

Two phases running together:

1. **Audio RMS peak detection:** downsamples the audio to 8 kHz mono with
   FFmpeg, computes RMS energy over 5-second windows with NumPy, and
   identifies the top 10 highest-energy windows. These timestamps are
   annotated as `[Energía alta en voz/risas]` in the transcript sent to the LLM.

2. **Ollama clip selection (`gemma3:27b`):** sends the annotated transcript to
   the LLM asking for viral clips of 30–55 seconds each with a clear setup and
   payoff. The response is validated with Pydantic (`ClipSelection`).

   **Chunking (long videos):** a single request would exceed `num_ctx` (8192),
   so the transcript is split into overlapping chunks:
   - Target size: **14 min** or **14 000 characters** per chunk (whichever hits
     first).
   - **150 s of overlap** between consecutive chunks, so no clip is lost at a
     seam.
   - Cuts are placed at the **largest silence gap** among the last 10 segments,
     so a chunk never starts or ends mid-segment.

   Each chunk is queried independently; clips that touch a chunk boundary are
   flagged and lose priority over complete clips during deduplication, which
   also removes the duplicates produced by the overlap.

   Filters applied to the LLM response:
   - `is_self_contained == True`
   - `viral_score >= 7`
   - Duration ≥ 15 s
   - Overlap deduplication (> 30% of the shorter clip's duration, preferring
     higher score then non-boundary clips)
   - In `--prompt` mode: clips longer than **120 s** are discarded (anti-
     hallucination safety cap, skipped for explicit time ranges)

   Timestamps are anchored to real words in `words.json` and snapped to
   natural pause or sentence boundaries (`_snap_to_sentence_boundary`).

   Target clip count scales with video length:
   | Video duration | Target clips |
   |---|---|
   | < 12 min | 2 |
   | 12–25 min | 4 |
   | > 25 min | 6 |

   Output: `proyectos/<ID>/clips.json`.

### `vision.py` — Webcam PiP detection

- Detects a streamer's face overlay using OpenCV **Haar cascades**.
- Samples 7 frames evenly distributed across the clip segment.
- A detection counts as a valid PiP only when the face is small (4–22% of frame
  width) and positioned in an edge zone (outer 35% horizontally or vertically).
- Returns a `WebcamBox` with even-numbered coordinates (required by NVENC)
  or `None` if fewer than 3 consistent detections are found.
- When no webcam is found, `render.py` falls back to blurred-background mode.

### `render.py` — Vertical rendering

Two steps per clip:

1. **`.ass` subtitle generation** (written to `proyectos/<ID>/subtitles/`):
   - Words are grouped in chunks of three.
   - The active word is highlighted in **electric yellow** (`&H0000FFFF&`) at
     115% scale; the others stay white.
   - If a title is provided, it appears for the first 3.2 s using the
     `HookTitle` style (top-centre, opaque background).

2. **FFmpeg `filter_complex` composition:**

   | Mode | Pipeline |
   |---|---|
   | **split** (webcam found) | `crop` webcam → `scale` 1080×960 `[cam]` · 9:8 crop → `scale` 1080×960 `[game]` · `vstack` · burn `.ass` |
   | **standard** (no webcam) | `scale` + `crop` → `gblur sigma=25` `[bg]` · `scale` `[fg]` · `overlay` centered · burn `.ass` |

   GPU encoding: `h264_nvenc` preset `p4`, CQ 19, `yuv420p`, AAC audio at
   192 kbps, EBU R128 loudness normalisation (−14 LUFS), `-movflags +faststart`.

### `pipeline.py` — CLI entry point

Orchestrates all four stages and exposes the `--layout`, `--prompt`,
`--force-analyze`, `--only-render`, and `--json-progress` flags. Final clips are
written to `proyectos/<ID>/clips/` and their subtitles to
`proyectos/<ID>/subtitles/`.

---

## Cached artifacts (`proyectos/<ID>/`)

```
proyectos/
└── <video-id>/              ← YouTube video ID or local_<stem>_<hash>
    ├── video.mp4            ← Downloaded source (YouTube only; local files stay in place)
    ├── audio.m4a            ← Extracted audio (stream copy)
    ├── transcript.json      ← Transcription segments
    ├── words.json           ← Word-level timestamps
    ├── clips.json           ← LLM-selected clips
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
real FFmpeg. All heavy dependencies are patched with `unittest.mock`.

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
python -m py_compile src/config.py src/download.py src/transcribe.py \
    src/analyze.py src/vision.py src/render.py src/pipeline.py
```

**Windows PowerShell:**
```powershell
.\.venv\Scripts\python.exe -m py_compile src/config.py src/download.py `
    src/transcribe.py src/analyze.py src/vision.py src/render.py src/pipeline.py
```

### Test coverage overview

| Test file | Covers |
|---|---|
| `test_download.py` | `extract_video_id`, local project ID, in-place file ingestion |
| `test_analyze.py` | Ollama retry logic, failure after all attempts exhausted |
| `test_pipeline.py` | `--only-render`, `--prompt`, `--json-progress`, chunk progress ordering |
| `test_render.py` | `.ass` generation, subtitle path handling |
| `test_vision.py` | Webcam detection logic |

### `pytest.ini`

```ini
[pytest]
pythonpath = .
testpaths = tests
```

---

## Advanced configuration

### Swap the Whisper or Ollama model

Edit `src/config.py`:

```python
WHISPER_MODEL = "large-v3-turbo"   # or "medium", "small", etc.
OLLAMA_MODEL  = "gemma3:27b"       # any model available in your Ollama instance
```

### Tune NVENC encoding quality

```python
NVENC_PRESET = "p4"   # p1 (fastest) … p7 (best quality)
NVENC_CQ     = "19"   # 0 = lossless, 51 = worst quality
```

---

## Suggested commit

```
docs: document in-place local ingestion, subtitles dir, chunking and --json-progress
```

---

## License

Personal / internal use. Contact the author before redistributing.
