"""Pre-dissection whole-video overview sheet & `VideoBrief` scouting."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import numpy.typing as npt

from cinecut.ingest.prepare import compute_media_hash
from cinecut.schemas import RationalFPS, VideoBrief

if TYPE_CHECKING:
    from cinecut.ai.base import AIBackend


def _format_mmss(ms: int) -> str:
    secs = max(0, ms // 1000)
    return f"{secs // 60:02d}:{secs % 60:02d}"


def _fit_tile(
    frame: cv2.typing.MatLike, tile_w: int, tile_h: int
) -> npt.NDArray[np.uint8]:
    arr = np.asarray(frame, dtype=np.uint8)
    h, w = arr.shape[:2]
    scale = min(tile_w / max(1, w), tile_h / max(1, h))
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    resized = np.asarray(
        cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA), dtype=np.uint8
    )
    canvas = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    ox = (tile_w - nw) // 2
    oy = (tile_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def build_overview_sheet(
    video_path: Path,
    video_fps: RationalFPS,
    duration_ms: int,
    out_path: Path,
    *,
    num_frames: int | None = None,
    cols: int = 4,
    tile_w: int = 320,
    tile_h: int = 180,
) -> tuple[Path, bytes]:
    """Sample evenly spaced uncropped frames into one overview contact sheet.

    Args:
        video_path: Path to source or proxy video.
        video_fps: Rational frame rate of `video_path`.
        duration_ms: Video duration in milliseconds.
        out_path: Cache JPEG path (`overview_sheet.jpg`).
        num_frames: Optional sample count (defaults to 20 for >5m, else 16).
        cols: Grid columns in output sheet.
        tile_w: Thumbnail width in pixels.
        tile_h: Thumbnail height in pixels.

    Returns:
        `(out_path, jpeg_bytes)` tuple.
    """
    n_samples = num_frames or (20 if duration_ms > 300_000 else 16)
    n_samples = max(4, n_samples)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for scouting: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frame = max(0, total_frames - 1) if total_frames > 0 else 0
    tiles: list[npt.NDArray[np.uint8]] = []
    try:
        for i in range(n_samples):
            frac = 0.02 + 0.96 * (i / max(1, n_samples - 1))
            ts_ms = round(duration_ms * frac)
            f_idx = min(max_frame, max(0, video_fps.ms_to_frame(ts_ms)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            tile = _fit_tile(frame, tile_w, tile_h)
            cv2.rectangle(tile, (0, 0), (96, 22), (0, 0, 0), -1)
            cv2.putText(
                tile,
                _format_mmss(ts_ms),
                (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
    finally:
        cap.release()

    if not tiles:
        blank = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        tiles = [blank]

    rows = max(1, (len(tiles) + cols - 1) // cols)
    blank = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    while len(tiles) < rows * cols:
        tiles.append(blank)

    grid_rows = [
        np.asarray(np.hstack(tiles[r * cols : (r + 1) * cols]), dtype=np.uint8)
        for r in range(rows)
    ]
    grid = np.asarray(np.vstack(grid_rows), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        raise RuntimeError("Failed to encode overview contact sheet.")
    jpeg_bytes = bytes(buf.tobytes())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(jpeg_bytes)
    return out_path, jpeg_bytes


def scout_video(
    video_path: Path,
    video_fps: RationalFPS,
    duration_ms: int,
    cache_dir: Path,
    backend: AIBackend,
    *,
    vibe: str,
    source_title: str = "",
    subject: str | None = None,
    use_cache: bool = True,
) -> VideoBrief:
    """Scout full uncropped video before shot dissection or cropping."""
    media_key = compute_media_hash(video_path)
    media_cache = cache_dir / "media" / media_key
    intent_hash = hashlib.sha256(
        f"{vibe}|{subject or ''}|{source_title}".encode()
    ).hexdigest()[:12]
    brief_path = media_cache / f"video_brief_{intent_hash}.json"
    if use_cache and brief_path.is_file():
        return VideoBrief.model_validate_json(
            brief_path.read_text(encoding="utf-8")
        )

    sheet_path = media_cache / "overview_sheet.jpg"
    if use_cache and sheet_path.is_file():
        sheet_bytes = sheet_path.read_bytes()
    else:
        _, sheet_bytes = build_overview_sheet(
            video_path, video_fps, duration_ms, sheet_path
        )

    brief = backend.summarize_video(
        sheet_bytes,
        duration_ms=max(1, duration_ms),
        vibe=vibe,
        source_title=source_title,
        subject=subject,
    )
    brief_path.parent.mkdir(parents=True, exist_ok=True)
    brief_path.write_text(
        brief.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return brief
