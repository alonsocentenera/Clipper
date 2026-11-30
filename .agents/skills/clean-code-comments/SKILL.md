---
name: clean-code-comments
description: Apply when writing, refactoring, or reviewing Python code in Clipper to prevent redundant AI-style comments and keep code clean.
---

# Clean Code & Comments Policy

## Comment Rules
1. **Explain WHY, never WHAT:** Never narrate obvious Python syntax (`# import libraries`, `# loop over clips`, `# return result`).
2. **Comment only non-obvious constraints:** Explain magic numbers, hardware workarounds, FFmpeg filter quirks, or OpenCV thresholds (e.g., why `MarginV=910` aligns with the split-screen seam or why dimensions must be even).
3. **No conversational residue:** Never leave comments like `# Fixed the bug here`, `# Updated as requested`, or `# Changed from X to Y`.
4. **No dead code:** Delete unused imports, functions, or commented-out blocks instead of keeping them "just in case".

## Python Style
- Use concise type hints (`Path`, `list[dict]`, `float | None`) on function signatures.
- Keep docstrings to 1–2 lines on public functions in `src/`; skip docstrings on trivial private helpers (`_even`, `_fmt_ass_time`).
- Write code, variable names, and comments in English; keep user-facing LLM prompts in `src/analyze.py` in Spanish.