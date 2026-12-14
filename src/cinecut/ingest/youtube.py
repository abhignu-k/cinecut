"""Optional URL ingestion via yt-dlp."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from cinecut.ingest.probe import IngestError


class MissingExtraError(RuntimeError):
    """Raised when an optional extra dependency is not installed."""


_YTSEARCH_RE = re.compile(r"^ytsearch(\d*):(.+)", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "into",
        "from",
        "audio",
        "video",
        "best",
        "of",
    }
)
_COMPILATION_HINTS = frozenset(
    {"highlights", "skills", "goals", "moments", "edit", "comp", "compilation"}
)
_FULL_MATCH_PENALTIES = frozenset(
    {"full match", "full game", "press conference", "podcast", "reaction"}
)


def _tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


def load_source_meta(media_path: Path) -> dict[str, Any]:
    """Load saved download metadata (`source_meta.json`) beside `media_path`."""
    meta_path = media_path.parent / "source_meta.json"
    if not meta_path.is_file():
        return {}
    try:
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, ValueError):
        return {}


def score_yt_candidate(
    entry: dict[str, Any],
    *,
    query: str,
    subject: str | None = None,
    vibe: str | None = None,
) -> float:
    """Score search hits favoring focused highlights over match recaps."""
    title = str(entry.get("title") or "").lower()
    duration_raw = entry.get("duration")
    dur = float(duration_raw) if isinstance(duration_raw, (int, float)) else 0.0

    q_toks = _tokens(query)
    s_toks = _tokens(subject)
    v_toks = _tokens(vibe)
    t_toks = _tokens(title)

    score = 0.0
    score += 3.0 * len(t_toks & s_toks)
    score += 1.5 * len(t_toks & q_toks)
    score += 0.5 * len(t_toks & v_toks)
    score += 1.0 * len(t_toks & _COMPILATION_HINTS)

    wants_full = "full" in q_toks and "match" in q_toks
    if not wants_full:
        for phrase in _FULL_MATCH_PENALTIES:
            if phrase in title:
                score -= 3.5

    if 45.0 <= dur <= 480.0:
        score += 3.0
    elif 20.0 <= dur <= 600.0:
        score += 1.5
    elif dur > 900.0 and not wants_full:
        score -= 5.0
    elif dur > 600.0 and not wants_full:
        score -= 3.0

    # Mildly penalize generic multi-team "vs" match titles when a solo subject
    # was requested and doesn't dominate or appear early in the title.
    if (
        s_toks
        and (" vs " in title or " v " in title)
        and not (s_toks <= t_toks)
    ):
        score -= 4.0
    return score


def is_url(source: str) -> bool:
    """Return True if source is an HTTP(S) URL or ytsearch query."""
    stripped = source.strip()
    if _YTSEARCH_RE.match(stripped):
        return bool(stripped.partition(":")[2].strip())
    parsed = urlparse(stripped)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _write_source_meta(out_dir: Path, info: dict[str, Any]) -> None:
    meta = {
        "title": str(info.get("title") or ""),
        "uploader": str(info.get("uploader") or ""),
        "duration": info.get("duration"),
        "webpage_url": str(info.get("webpage_url") or info.get("url") or ""),
    }
    (out_dir / "source_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


def resolve_media_source(
    source: str,
    cache_dir: Path,
    *,
    kind: Literal["video", "audio"],
    subject: str | None = None,
    vibe: str | None = None,
) -> Path:
    """Resolve a local path or download a URL/search via optional `yt-dlp`.

    Args:
        source: Local filesystem path, HTTP(S) URL, or `ytsearch1:` query.
        cache_dir: Root cache directory for downloaded media.
        kind: Whether downloading video or audio.
        subject: Optional focal subject used to rank `ytsearch` video hits.
        vibe: Optional director vibe used to rank `ytsearch` video hits.

    Returns:
        Path to the local media file.

    Raises:
        FileNotFoundError: If a local path does not exist.
        IngestError: If a search/playlist yields no downloadable entries.
        MissingExtraError: If a URL/query is given without `cinecut[yt]`.
    """
    if not is_url(source):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Media file not found: {source}")
        return path

    try:
        yt_dlp = importlib.import_module("yt_dlp")
    except ImportError as exc:
        raise MissingExtraError(
            "URL ingestion requires the optional extra: "
            "pip install 'cinecut[yt]'"
        ) from exc

    key_seed = (
        f"{source}|{subject or ''}"
        if kind == "video" and _YTSEARCH_RE.match(source.strip())
        else source
    )
    url_key = hashlib.sha256(key_seed.encode("utf-8")).hexdigest()[:16]
    out_dir = cache_dir / "downloads" / url_key
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(out_dir / f"{kind}.%(ext)s")

    ydl_opts: dict[str, object] = {
        "outtmpl": out_tmpl,
        "quiet": True,
        "no_warnings": True,
        "format": (
            "bestaudio/best" if kind == "audio" else "bestvideo+bestaudio/best"
        ),
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        target = source
        match = _YTSEARCH_RE.match(source.strip())
        if kind == "video" and match and match.group(1) in ("", "1"):
            query_body = match.group(2).strip()
            triage: dict[str, Any] = ydl.extract_info(
                f"ytsearch5:{query_body}", download=False
            )
            raw_candidates = triage.get("entries") or ()
            candidates = [
                entry for entry in raw_candidates if isinstance(entry, dict)
            ]
            if candidates:
                best = max(
                    candidates,
                    key=lambda item: score_yt_candidate(
                        item, query=query_body, subject=subject, vibe=vibe
                    ),
                )
                picked_url = best.get("webpage_url") or best.get("url")
                if isinstance(picked_url, str) and picked_url.strip():
                    target = picked_url.strip()

        info: dict[str, Any] = ydl.extract_info(target, download=True)
        if "entries" in info:
            raw_entries = info.get("entries") or ()
            entries = [
                entry for entry in raw_entries if isinstance(entry, dict)
            ]
            if not entries:
                raise IngestError(f"No downloadable media found for: {source}")
            info = entries[0]
        _write_source_meta(out_dir, info)
        req_downloads = info.get("requested_downloads") or []
        if req_downloads and req_downloads[0].get("filepath"):
            return Path(str(req_downloads[0]["filepath"]))
        return Path(str(ydl.prepare_filename(info)))
