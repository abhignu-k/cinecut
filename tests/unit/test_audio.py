import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from cinecut.audio import (
    analyze_audio,
    extract_stem_curves,
    select_highlight_window,
    synthesize_hit_sfx_track,
)
from cinecut.ingest.youtube import MissingExtraError
from cinecut.schemas import HitSfxEvent, HitSfxKind, SectionLabel, SongSection


def _write_click_track(
    path: Path, bpm: float = 120.0, dur_s: float = 8.0
) -> Path:
    sr = 22050
    n_samples = int(sr * dur_s)
    y = np.zeros(n_samples, dtype=np.float32)
    step = int(sr * (60.0 / bpm))
    for i, idx in enumerate(range(0, n_samples - 500, step)):
        amp = 0.2 if idx < n_samples // 2 else 0.9
        t = np.arange(500, dtype=np.float32) / sr
        y[idx : idx + 500] += amp * np.sin(
            2 * np.pi * (220.0 + (i % 4) * 55) * t
        )
    sf.write(str(path), y, sr)
    return path


def test_select_highlight_window_prefers_buildup_and_drop() -> None:
    sections = [
        SongSection(
            start_ms=0, end_ms=20000, label=SectionLabel.INTRO, energy=0.2
        ),
        SongSection(
            start_ms=20000, end_ms=35000, label=SectionLabel.BUILDUP, energy=0.6
        ),
        SongSection(
            start_ms=35000, end_ms=60000, label=SectionLabel.DROP, energy=0.95
        ),
    ]
    start, end = select_highlight_window(
        duration_ms=60000, sections=sections, target_duration_ms=30000
    )
    assert end - start == 30000
    assert start <= 35000 < end

    assert select_highlight_window(
        duration_ms=60000,
        sections=sections,
        target_duration_ms=30000,
        full_audio=True,
    ) == (0, 60000)

    assert select_highlight_window(
        duration_ms=60000,
        sections=sections,
        target_duration_ms=10000,
        audio_start_ms=5000,
    ) == (5000, 15000)


def test_select_highlight_window_skips_loud_intro_for_real_drop() -> None:
    sections = [
        SongSection(
            start_ms=0, end_ms=25000, label=SectionLabel.DROP, energy=0.72
        ),
        SongSection(
            start_ms=25000,
            end_ms=40000,
            label=SectionLabel.BUILDUP,
            energy=0.40,
        ),
        SongSection(
            start_ms=40000, end_ms=70000, label=SectionLabel.DROP, energy=0.98
        ),
    ]
    start, end = select_highlight_window(
        duration_ms=70000, sections=sections, target_duration_ms=30000
    )
    assert end - start == 30000
    assert start >= 20000
    assert start <= 40000 < end


def test_analyze_audio_extracts_beats_and_sections(tmp_path: Path) -> None:
    wav = _write_click_track(tmp_path / "click.wav", bpm=120.0, dur_s=8.0)
    analysis = analyze_audio(wav, target_duration_ms=4000)
    assert analysis.duration_ms == 8000
    assert 80.0 <= analysis.bpm <= 180.0
    assert len(analysis.beats_ms) >= 4
    assert len(analysis.sections) >= 1
    assert (
        analysis.selected_window_end_ms - analysis.selected_window_start_ms
        == 4000
    )


def test_extract_stem_curves_missing_demucs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav = tmp_path / "dummy.wav"
    wav.write_bytes(b"RIFF")
    monkeypatch.setitem(sys.modules, "demucs", None)
    with pytest.raises(MissingExtraError, match="cinecut\\[stems\\]"):
        extract_stem_curves(wav, [0, 500, 1000], 2000)


def test_select_highlight_window_beats_and_groovy_drop(
    tmp_path: Path,
) -> None:
    sections = [
        SongSection(
            start_ms=0, end_ms=10000, label=SectionLabel.DROP, energy=0.80
        ),
        SongSection(
            start_ms=10000,
            end_ms=25000,
            label=SectionLabel.BUILDUP,
            energy=0.52,
        ),
        SongSection(
            start_ms=25000, end_ms=55000, label=SectionLabel.DROP, energy=0.88
        ),
        SongSection(
            start_ms=55000,
            end_ms=70000,
            label=SectionLabel.OUTRO,
            energy=0.35,
        ),
    ]
    beats = list(range(0, 70001, 500))
    start, end = select_highlight_window(
        duration_ms=70000,
        sections=sections,
        target_duration_ms=30000,
        beats_ms=beats,
    )
    assert end - start == 30000
    assert start in beats
    assert 10000 <= start <= 25000

    # Ensure steady-groove synthetic song surfaces DROP via adaptive threshold.
    sr = 22050
    t_total = np.linspace(0.0, 16.0, int(16.0 * sr), endpoint=False)
    env = np.where((t_total >= 6.0) & (t_total <= 12.0), 0.72, 0.45)
    sig = (
        env
        * (
            0.5 * np.sin(2 * np.pi * 90.0 * t_total)
            + 0.5 * np.sin(2 * np.pi * 660.0 * t_total)
        )
    ).astype(np.float32)
    groove_wav = tmp_path / "groove.wav"
    sf.write(str(groove_wav), sig, sr)
    analysis = analyze_audio(groove_wav, target_duration_ms=8000)
    assert any(s.label == SectionLabel.DROP for s in analysis.sections)


def test_synthesize_hit_sfx_track_generates_stereo_wav(tmp_path: Path) -> None:
    assert synthesize_hit_sfx_track([], 2000, tmp_path / "empty.wav") is None
    out = synthesize_hit_sfx_track(
        [
            HitSfxEvent(kind=HitSfxKind.RISER, dst_ms=0, gain=0.4),
            HitSfxEvent(kind=HitSfxKind.DROP_IMPACT, dst_ms=1200, gain=0.7),
            HitSfxEvent(kind=HitSfxKind.WHOOSH, dst_ms=1800, gain=0.4),
        ],
        duration_ms=2500,
        out_path=tmp_path / "hits.wav",
    )
    assert out is not None and out.exists()
    data, sr = sf.read(str(out), dtype="float32")
    assert sr == 48000
    assert data.shape == (120000, 2)
    assert float(np.max(np.abs(data))) <= 0.86
