---
name: cinecut-colab
description: Run and edit cinecut using Google Colab GPU-hosted Gemma 4 (Drive-cached via OLLAMA_MODELS and editable repo at MyDrive/cinecut/repo) via agy remote-control inside Colab, direct notebook execution, or --allow-remote-gemma HTTPS tunnels.
---

# `cinecut` Colab + Drive Gemma 4 Runbook

Use this workflow whenever the user wants to run or iterate on `cinecut` without spending `GEMINI_API_KEY` tokens by leveraging [notebooks/cinecut_colab.ipynb](../../notebooks/cinecut_colab.ipynb) on a Google Colab GPU (`T4`, `L4`, or `A100`) with model weights (`OLLAMA_MODELS=/content/drive/MyDrive/cinecut/ollama_models`), editable code (`/content/drive/MyDrive/cinecut/repo`), caches, and outputs stored in Google Drive.

## 1. Gemma 4 Tier Selection (Match Active Colab GPU VRAM)

- **T4 (`16 GB` VRAM):** `gemma4:12b` (~8 GB weights; best quality fitting cleanly in 16 GB VRAM alongside `num_ctx=16384`). Fall back to `gemma4:e4b` if needed for speed.
- **L4 (`24 GB` VRAM):** `gemma4:26b` (MoE, ~18 GB weights / ~4B active params per token).
- **A100 (`40+ GB` VRAM):** `gemma4:31b` (dense flagship, ~20 GB weights).

## 2. Primary Web-App Workflow (`agy remote-control` Inside Colab)

When Cell 4 of `notebooks/cinecut_colab.ipynb` connects the Colab GPU directly to `antigravity.google.com` as `colab-gpu`:
1. Working directory is already the editable Drive repo (`/content/drive/MyDrive/cinecut/repo`).
2. Confirm Ollama + GPU model tags before running (`cinecut doctor --json`).
3. Run `cinecut` with `--engine gemma --local-model <tier> --stems --cache-dir /content/drive/MyDrive/cinecut/cache --out /content/drive/MyDrive/cinecut/outputs/<name>.mp4`.
4. Never fall back silently to `--engine gemini`; keep all planning on local Colab Ollama (`http://127.0.0.1:11434`).
5. Notice edits made directly in `/content/drive/MyDrive/cinecut/repo` take effect immediately (editable install); commit/push or leave `SYNC_FROM_GITHUB=False` when testing uncommitted Drive tweaks.

## 3. Phone Loop With Antigravity Remote Agents

If editing from `antigravity.google.com` Remote Agents on GitHub (`abhignu-k/cinecut`):
1. Remote Agent commits/pushes changes to a branch (e.g., `feat/my-tweak`).
2. In Colab Cell 3, set `GIT_REF` to that branch (with `SYNC_FROM_GITHUB=True`) and run Cells 3 & 5.

## 4. Mode B — Running Externally Using a Colab HTTPS Tunnel

When the user runs Cell 6 and pastes a `https://<slug>.trycloudflare.com` URL:
1. Verify health first:
   ```bash
   .venv/bin/cinecut doctor --local-url "<TUNNEL_URL>" --allow-remote-gemma --json
   ```
   - Never strip `--allow-remote-gemma` or pass plain `http://` on a remote host (`GemmaBackend` rejects unencrypted remote URLs).
2. Execute edit with `--engine gemma --local-model <tier> --local-url "<TUNNEL_URL>" --allow-remote-gemma` (adding `--videotoolbox` on macOS).
