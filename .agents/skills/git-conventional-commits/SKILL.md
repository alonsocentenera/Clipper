---
name: git-conventional-commits
description: Apply when writing git commit messages to maintain a consistent Conventional Commits history in Clipper.
---

# Conventional Commits (Clipper)

## Format
`<type>(<scope>): <subject>`

## Types
- `feat`: New feature or module
- `fix`: Bug fix
- `refactor`: Code restructuring without behavior change
- `perf`: Performance or GPU/FFmpeg optimization
- `docs`: Documentation (`README.md`, `AGENTS.md`, skills)
- `chore`: Dependencies, `.gitignore`, tooling
- `style`: Formatting only (no logic change)

## Valid Scopes for Clipper
Use the affected module name: `download`, `transcribe`, `analyze`, `vision`, `render`, `pipeline`, `config`, `deps`. Omit scope if the change spans the whole repo.

## Examples
- `feat(vision): add Haar cascade webcam detection for split-screen`
- `fix(render): escape Windows drive colon in ASS subtitle path`
- `perf(render): enable CUDA hwaccel with h264_nvenc preset p4`
- `chore: ignore local agent cache directories`

## Rules & Checklist
- Subject in English, imperative mood ("add", not "added"), lowercase, under 72 chars, no trailing period.
- One logical change per commit. Never write vague messages ("fix bug", "update code", "WIP").
- Only add a `Co-Authored-By:` footer on substantial AI-assisted changes; skip it for trivial edits.