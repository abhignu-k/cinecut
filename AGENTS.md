# cinecut Agent Handoff & Workspace Guide

This file is automatically loaded by Antigravity CLI (`agy`), Antigravity Remote Agents, and Colab GPU sessions (`colab-gpu`) working inside `cinecut`.

## 1. Project Overview

`cinecut` is a Python CLI (`3.11`–`3.13`) that turns raw video (sports, film, anime, motorsport) + music into a rhythm- and narrative-synced edit driven by a `--vibe` director prompt, producing both an FFmpeg-rendered MP4 and an editable OpenTimelineIO (`.otio`) timeline.

### Repository Layout

- `src/cinecut/cli.py`: Typer CLI (`cinecut doctor`, `cinecut recommend`, `cinecut script`, `cinecut analyze`, `cinecut plan`, `cinecut edit`). Note `--gemini-model` defaults to `gemini-3.8-flash` unless overridden (e.g. `gemini-4-hydrogen`).
- `src/cinecut/ingest/`: `ffprobe` metadata, VFR/rotation/SAR → CFR proxy normalization, 48 kHz WAV audio prep, `yt-dlp` download + `ytsearch5` video candidate triage (`source_meta.json`).
- `src/cinecut/audio/`: `librosa` beat/downbeat/section analysis, chorus-aware windowing, optional Demucs `--stems` separation, and `sfx_hits.py` procedural riser/drop-impact/whoosh WAV synthesis.
- `src/cinecut/vision/`: Pre-dissection uncropped `scout.py` (`overview_sheet.jpg` -> `VideoBrief` + `focus_windows`), PySceneDetect shot detection, OpenCV motion/sharpness/`crop_x_norm` scoring, letterbox stripping, keyframe contact sheets.
- `src/cinecut/ai/`: `GeminiBackend`, `GemmaBackend` (Ollama multimodal + `--allow-remote-gemma` HTTPS support, `num_ctx=16384`), `MockBackend`, `VideoBrief` + Scriptwriter → Director prompts with 1:1 thumbnail-to-shot alignment (`64` Gemini / `48` Gemma).
- `src/cinecut/planner/`: Beat snapping, frame-grid alignment, speed/duration clamping, per-clip framing propagation, text overlay & hit SFX scheduling, deterministic timeline validation.
- `src/cinecut/compositor/` & `src/cinecut/export/`: FFmpeg `-filter_complex_script` renderer (per-clip `crop`/`vertical_strip`/`scope_239`/`blur`/`cinema`, `aspect_expand` reveal bars, `drawtext` situational overlays, multi-bus `amix`, `--videotoolbox`) and `.otio` exporter (`HitSFX` track + beat/text markers).
- `notebooks/cinecut_colab.ipynb`: Google Colab workflow with Drive-persisted Gemma 4 weights, editable Drive repo, and `agy remote-control` (`colab-gpu`).
- `.agents/skills/cinecut-colab/SKILL.md`: Detailed Colab / Drive / Cloudflare tunnel runbook.
- `docs/architecture.md` & `docs/schemas/`: Canonical architecture and JSON schemas.

## 2. Google Colab + Drive Rules (`colab-gpu`)

When running on Colab (`cwd=/content/drive/MyDrive/cinecut/repo`):

1. **Drive Persistence:**
   - Ollama model weights: `OLLAMA_MODELS=/content/drive/MyDrive/cinecut/ollama_models`
   - Active GPU model tier is in `$CINECUT_GEMMA_MODEL`:
     - **T4 (16 GB):** `gemma4:12b` (or `gemma4:e4b`)
     - **L4 (24 GB):** `gemma4:26b`
     - **A100 (40+ GB):** `gemma4:31b`
   - Put media caches in `/content/drive/MyDrive/cinecut/cache` and outputs in `/content/drive/MyDrive/cinecut/outputs/`.
2. **Never Burn Gemini Quota Silently:**
   - Always use `--engine gemma --local-model "${CINECUT_GEMMA_MODEL:-gemma4:12b}"` against local Ollama (`http://127.0.0.1:11434`), or `--engine mock` for deterministic dry runs. Never fall back silently to `--engine gemini` unless the user explicitly asks for it.
   - Use `--stems` when on CUDA GPU.
   - Verify runtime health with `cinecut doctor --json` before long runs.
3. **Editable Install & Git Sync:**
   - `/content/drive/MyDrive/cinecut/repo` is installed editable (`pip install -e ...`), so code changes take effect immediately.
   - Remember Colab Cell 3 only pulls from GitHub when the working tree has no uncommitted edits (`SYNC_FROM_GITHUB=True`). Commit and push clean changes to `main` (or a feature branch) when ready to persist across environments.

## 3. Coding Conventions & Quality Gates

- Keep deterministic timing invariants intact: beat alignment tolerances, shot bounds, frame-grid alignment, and speed-duration conservation checks in `src/cinecut/planner/solver.py`.
- Keep all tuning flags defaulting to `auto` where supported (`--aspect auto`, `--grade auto`, `--sfx-mix auto`), preserving explicit overrides (`native`, `9:16`, `4:5`, `4:3`, `16:9`, etc.).
- Preserve existing docstrings, comments, and schemas unless updating them intentionally; keep `cinecut` naming as-is until v1.0.
- Note on `notebooks/cinecut_colab.ipynb`: keep Colab `#@title` / `#@param` comments untouched by `ruff format` so Colab form fields continue rendering properly.

### Required Verification Commands Before Committing

Run all checks (inside `.venv/bin/...` locally, or active Colab Python env):

```bash
ruff format --check src tests
ruff check src tests
mypy src tests
NUMBA_CACHE_DIR=/tmp/numba_cache CI=true pytest --cov=cinecut --cov-fail-under=80
```

## 4. Current Workflow & Next Priorities

- **Infrastructure (`v0.1`–`v0.6`):** Script-then-Direct planning (`EditScript`), `native`/`9:16` flexible framing + pan tracking, Colab Drive-cached Gemma 4 + `--allow-remote-gemma`, and `agy remote-control` (`colab-gpu`) are all shipped and CI-green on `main`.
- **Active Goal:** Run and evaluate real creative edits (e.g., Jude Bellingham highlights + `Baby Wow`) on Colab GPU with Gemma 4 + `--stems`, review rendered MP4s in Google Drive, and iterate on director/scriptwriter pacing, hook impact, and visual variety based on real outputs.
