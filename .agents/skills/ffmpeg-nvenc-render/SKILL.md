---
name: ffmpeg-nvenc-render
description: Apply when modifying src/render.py, src/vision.py, FFmpeg filter_complex graphs, ASS subtitles, or video encoding settings.
---

# FFmpeg, NVENC & Split-Screen Rules (RTX 5070 Ti / Windows)

## Hardware & Encoding Defaults
- Target hardware is **Windows 11 + NVIDIA RTX 5070 Ti (16GB VRAM)**.
- Preserve `-hwaccel cuda`, `-c:v h264_nvenc`, `-pix_fmt yuv420p`, and `-movflags +faststart`. Do not downgrade to `libx264` CPU encoding unless explicitly requested.
- Always normalize audio with `loudnorm=I=-14:TP=-1.5:LRA=11` and map audio optionally (`-map 0:a:0?`) so silent clips do not crash FFmpeg.

## Critical Pitfalls to Avoid
1. **Windows ASS path escaping:** In FFmpeg's `ass='...'` filter, convert `\` to `/` AND escape the drive colon (`C:/...` -> `C\:/...`).
2. **Even dimensions only:** `yuv420p` and `h264_nvenc` fail on odd pixel widths/heights. Every `crop` or `scale` coordinate coming from `src/vision.py` must be forced to an even integer.
3. **Safe subtitle positioning:**
   - Split-screen (`1080x960` cam + `1080x960` game via `vstack`): place subtitles on the center seam (`MarginV=910`).
   - Standard blurred background: place subtitles above TikTok/Shorts UI (`MarginV=340`).