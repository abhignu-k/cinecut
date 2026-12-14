---
name: cinecut-colab
description: Run cinecut using Google Colab GPU-hosted Gemma 4 (Drive-cached via OLLAMA_MODELS) instead of consuming Gemini API quota, either directly inside Colab or from Mac via --allow-remote-gemma HTTPS tunnels.
---

# `cinecut` Colab + Drive Gemma 4 Runbook

Use this workflow whenever the user wants to run `cinecut` without spending `GEMINI_API_KEY` tokens by leveraging [notebooks/cinecut_colab.ipynb](../../notebooks/cinecut_colab.ipynb) on a Google Colab GPU (`T4`, `L4`, or `A100`) with model weights persisted in Google Drive (`/content/drive/MyDrive/cinecut/ollama_models`).

## 1. Gemma 4 Tier Selection (Match Active Colab GPU VRAM)

- **T4 (`16 GB` VRAM):** `gemma4:12b` (~8 GB weights; best quality fitting cleanly in 16 GB VRAM alongside `num_ctx=16384`). Fall back to `gemma4:e4b` if needed for speed.
- **L4 (`24 GB` VRAM):** `gemma4:26b` (MoE, ~18 GB weights / ~4B active params per token).
- **A100 (`40+ GB` VRAM):** `gemma4:31b` (dense flagship, ~20 GB weights).

## 2. Mode A — Running Inside Colab (`agy` or Notebook)

When operating inside a Colab terminal (`Cmd/Ctrl+Shift+P` -> Antigravity CLI) or Cell 3:
1. Ensure Drive is mounted and `OLLAMA_MODELS=/content/drive/MyDrive/cinecut/ollama_models` is exported before starting `ollama serve`.
2. Verify Ollama health (`cinecut doctor --json`).
3. Run `cinecut` with `--engine gemma --local-model <tier>` (and `--stems` if Demucs is installed, since Colab GPUs accelerate Demucs cleanly).
4. Write outputs and `--cache-dir` under `/content/drive/MyDrive/cinecut/` so nothing is lost if the 90-minute Colab session disconnects.

## 3. Mode B — Running on Mac Using a Colab HTTPS Tunnel

When the user starts Cell 4 of `notebooks/cinecut_colab.ipynb` and provides a `https://<slug>.trycloudflare.com` URL:
1. **Preflight first:** verify the tunnel and pulled model tags before launching an edit:
   ```bash
   .venv/bin/cinecut doctor --local-url "<TUNNEL_URL>" --allow-remote-gemma --json
   ```
   - Never strip `--allow-remote-gemma` or pass plain `http://` on a remote host (`GemmaBackend` rejects unencrypted remote URLs).
   - Never fall back silently to `--engine gemini` if the Colab tunnel is down; report the unreachable `local_gemma` check and ask whether to reconnect or use `--engine mock`.
2. **Execute edit locally with VideoToolbox:**
   ```bash
   .venv/bin/cinecut edit \
     --video "<VIDEO>" \
     --audio "<AUDIO>" \
     --vibe "<VIBE>" \
     --engine gemma \
     --local-model "<gemma4:12b|gemma4:26b|gemma4:31b>" \
     --local-url "<TUNNEL_URL>" \
     --allow-remote-gemma \
     --videotoolbox \
     --cache-dir "<CACHE_DIR>"
   ```
3. Notice `GemmaBackend` defaults to `timeout=240.0` seconds and `num_ctx=16384` so first cold loads from Google Drive FUSE mounts succeed cleanly on a T4 GPU.
