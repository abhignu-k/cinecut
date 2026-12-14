"""Procedural 48 kHz drop, riser, and transition whoosh SFX synthesizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf

from cinecut.schemas import HitSfxEvent, HitSfxKind


def _make_riser(sr: int, dur_ms: int = 1400) -> npt.NDArray[np.float32]:
    n = max(1, round(sr * dur_ms / 1000))
    t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
    freq = 90.0 + 480.0 * (t**2)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
    tone = np.sin(phase)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.25, size=n).astype(np.float32)
    env = (t**1.8) * np.minimum(1.0, (1.0 - t) * 20.0)
    mono = (0.55 * tone + 0.45 * noise) * env
    return np.asarray(np.stack([mono, mono], axis=1), dtype=np.float32)


def _make_drop_impact(sr: int, dur_ms: int = 650) -> npt.NDArray[np.float32]:
    n = max(1, round(sr * dur_ms / 1000))
    t = np.linspace(0.0, dur_ms / 1000.0, n, endpoint=False, dtype=np.float32)
    freq = 36.0 + 72.0 * np.exp(-t * 14.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
    sub = np.sin(phase) * np.exp(-t * 5.2)
    rng = np.random.default_rng(7)
    transient = rng.normal(0.0, 0.6, size=n).astype(np.float32) * np.exp(
        -t * 36.0
    )
    attack = np.minimum(1.0, t / 0.004)
    mono = np.tanh((0.85 * sub + 0.5 * transient) * attack)
    return np.asarray(np.stack([mono, mono], axis=1), dtype=np.float32)


def _make_whoosh(sr: int, dur_ms: int = 320) -> npt.NDArray[np.float32]:
    n = max(1, round(sr * dur_ms / 1000))
    t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(19)
    raw = rng.normal(0.0, 0.5, size=n).astype(np.float32)
    # Smooth noise with light cosine window and stereo pan shimmer.
    kernel = np.ones(9, dtype=np.float32) / 9.0
    shaped = np.convolve(raw, kernel, mode="same").astype(np.float32)
    env = np.sin(np.pi * t) ** 1.4
    pan_l = np.sqrt(1.0 - 0.3 * t)
    pan_r = np.sqrt(0.7 + 0.3 * t)
    return np.asarray(
        np.stack([shaped * env * pan_l, shaped * env * pan_r], axis=1),
        dtype=np.float32,
    )


def synthesize_hit_sfx_track(
    hit_events: list[HitSfxEvent],
    duration_ms: int,
    out_path: Path,
    *,
    sample_rate: int = 48000,
) -> Path | None:
    """Render procedural `HitSfxEvent` cues into a stereo WAV timeline bed.

    Args:
        hit_events: Timeline-aligned hit SFX events.
        duration_ms: Total output duration in milliseconds.
        out_path: Destination WAV file path.
        sample_rate: Output sample rate (default 48 kHz).

    Returns:
        `out_path` if at least one event was rendered, else `None`.
    """
    if not hit_events or duration_ms <= 0:
        return None

    total_samples = max(1, round(sample_rate * duration_ms / 1000))
    mix = np.zeros((total_samples, 2), dtype=np.float32)
    bank = {
        HitSfxKind.RISER: _make_riser(sample_rate),
        HitSfxKind.DROP_IMPACT: _make_drop_impact(sample_rate),
        HitSfxKind.WHOOSH: _make_whoosh(sample_rate),
    }

    for event in hit_events:
        if event.gain <= 0.0:
            continue
        start_idx = max(0, round(sample_rate * event.dst_ms / 1000))
        if start_idx >= total_samples:
            continue
        clip = bank[event.kind] * float(event.gain)
        usable = min(len(clip), total_samples - start_idx)
        mix[start_idx : start_idx + usable] += clip[:usable]

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.85:
        mix *= 0.85 / peak

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), mix, sample_rate, subtype="PCM_16")
    return out_path
