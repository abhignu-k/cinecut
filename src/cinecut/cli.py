"""Command-line interface for cinecut."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from cinecut import __version__
from cinecut.ai import (
    AIBackend,
    AIBackendError,
    GeminiBackend,
    GemmaBackend,
    MockBackend,
)
from cinecut.audio import analyze_audio, synthesize_hit_sfx_track
from cinecut.compositor import CompositorError, render_timeline
from cinecut.doctor import run_doctor
from cinecut.export import export_otio
from cinecut.ingest import (
    IngestError,
    MissingExtraError,
    load_source_meta,
    prepare_audio,
    prepare_video,
    prepare_video_sfx,
    probe_media,
    resolve_media_source,
)
from cinecut.planner import PlannerError, solve_timeline
from cinecut.schemas import (
    AspectPreset,
    AudioAnalysis,
    EditScript,
    EditTimeline,
    EngineType,
    FramingMode,
    FramingStrategy,
    GradePreset,
    RationalFPS,
    ShotCatalog,
    VideoBrief,
    resolve_output_spec,
)
from cinecut.vision import index_video_shots, scout_video

app = typer.Typer(
    name="cinecut",
    help="cinecut: Context-aware AI multi-genre cinematic edit engine.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _version_callback(value: bool) -> None:
    """Print the package version and exit when --version is passed."""
    if value:
        typer.echo(f"cinecut {__version__}")
        raise typer.Exit()


def _build_backend(
    engine: EngineType,
    local_url: str,
    local_model: str,
    gemini_model: str,
    *,
    allow_remote_gemma: bool = False,
) -> AIBackend:
    """Instantiate the requested AI backend."""
    if engine == EngineType.MOCK:
        return MockBackend()
    if engine == EngineType.GEMMA:
        return GemmaBackend(
            local_url=local_url,
            model=local_model,
            allow_remote=allow_remote_gemma,
        )
    return GeminiBackend(model=gemini_model)


_AllowRemoteGemmaOpt = Annotated[
    bool,
    typer.Option(
        "--allow-remote-gemma",
        help="Allow HTTPS remote Ollama tunnel URLs (e.g. Colab).",
    ),
]


def _parse_sfx_mix(raw_value: str) -> float | Literal["auto"]:
    """Parse CLI `--sfx-mix` as `'auto'` or float in `[0.0, 1.0]`."""
    cleaned = raw_value.strip().lower()
    if cleaned == "auto":
        return "auto"
    try:
        parsed = float(cleaned)
    except ValueError as exc:
        raise typer.BadParameter(
            "sfx-mix must be 'auto' or a float in [0.0, 1.0]."
        ) from exc
    if not (0.0 <= parsed <= 1.0):
        raise typer.BadParameter(
            "sfx-mix must be 'auto' or a float in [0.0, 1.0]."
        )
    return parsed


def _load_or_build_script(
    backend: AIBackend,
    audio_analysis: AudioAnalysis,
    catalog: ShotCatalog,
    vibe: str,
    *,
    script_path: Path | None,
    two_pass: bool,
    brief: VideoBrief | None = None,
    subject: str | None = None,
) -> EditScript | None:
    """Load an explicit `--script` JSON or run Stage-1 scriptwriting."""
    if script_path is not None:
        return EditScript.model_validate_json(
            script_path.read_text(encoding="utf-8")
        )
    if two_pass:
        return backend.generate_script(
            audio_analysis, catalog, vibe, brief=brief, subject=subject
        )
    return None


def _print_edit_script(script_obj: EditScript, target: Console) -> None:
    """Render a compact narrative `EditScript` summary table."""
    target.print(f"[cyan]Script logline:[/cyan] {script_obj.logline}")
    target.print(
        f"[dim]Arc: {script_obj.arc_summary} | "
        f"aspect={script_obj.recommended_aspect.value} | "
        f"grade={script_obj.recommended_grade.value}[/dim]"
    )
    table = Table(title="cinecut narrative script")
    table.add_column("#")
    table.add_column("Span (ms)")
    table.add_column("Section")
    table.add_column("Pacing")
    table.add_column("Story Goal")
    for beat in script_obj.beats:
        table.add_row(
            str(beat.beat_index),
            f"{beat.dst_start_ms}-{beat.dst_end_ms}",
            beat.section.value,
            beat.pacing_style,
            beat.story_goal,
        )
    target.print(table)


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the cinecut version and exit.",
        ),
    ] = False,
) -> None:
    """Top-level CLI callback for cinecut."""
    _ = version


@app.command()
def doctor(
    local_url: Annotated[
        str, typer.Option("--local-url", help="Local Ollama/llama.cpp URL.")
    ] = "http://127.0.0.1:11434",
    allow_remote_gemma: _AllowRemoteGemmaOpt = False,
    json_out: Annotated[
        bool, typer.Option("--json", help="Emit JSON output.")
    ] = False,
) -> None:
    """Check system binaries, optional extras, and AI backend readiness."""
    checks = run_doctor(local_url=local_url, allow_remote=allow_remote_gemma)
    if json_out:
        typer.echo(
            json.dumps({"checks": [asdict(c) for c in checks]}, indent=2)
        )
        return
    table = Table(title="cinecut doctor")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")
    for chk in checks:
        table.add_row(chk.name, "OK" if chk.ok else "WARN", chk.detail)
    console.print(table)


@app.command()
def analyze(
    video: Annotated[str, typer.Option("--video", help="Video file or URL.")],
    audio: Annotated[str, typer.Option("--audio", help="Audio file or URL.")],
    stems: Annotated[
        bool, typer.Option("--stems", help="Enable Demucs stem curves.")
    ] = False,
    audio_start: Annotated[
        float | None, typer.Option("--audio-start", help="Start offset (sec).")
    ] = None,
    duration: Annotated[
        float, typer.Option("--duration", min=0.25, help="Target sec.")
    ] = 45.0,
    full_audio: Annotated[
        bool, typer.Option("--full-audio", help="Use full audio track.")
    ] = False,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="Cache directory.")
    ] = Path(".cinecut_cache"),
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Bypass cached intermediates.")
    ] = False,
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Directory for JSON outputs.")
    ] = Path(".cinecut_cache/latest"),
    json_out: Annotated[
        bool, typer.Option("--json", help="Emit JSON summary.")
    ] = False,
) -> None:
    """Run ingest, audio analysis, and vision shot indexing."""
    try:
        raw_video = resolve_media_source(video, cache_dir, kind="video")
        raw_audio = resolve_media_source(audio, cache_dir, kind="audio")
        render_video, media_info = prepare_video(
            raw_video, cache_dir, use_cache=not no_cache
        )
        raw_info = (
            media_info if render_video == raw_video else probe_media(raw_video)
        )
        sfx_wav = prepare_video_sfx(
            raw_video, raw_info, cache_dir, use_cache=not no_cache
        )
        wav_path = prepare_audio(raw_audio, cache_dir, use_cache=not no_cache)
        audio_analysis = analyze_audio(
            wav_path,
            target_duration_ms=round(duration * 1000),
            audio_start_ms=(
                round(audio_start * 1000) if audio_start is not None else None
            ),
            full_audio=full_audio,
            use_stems=stems,
        )
        catalog = index_video_shots(
            render_video,
            media_info.fps,
            cache_dir,
            has_audio=raw_info.has_audio,
            use_cache=not no_cache,
        )
    except (FileNotFoundError, IngestError, MissingExtraError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    audio_json = out_dir / "audio.json"
    shots_json = out_dir / "shots.json"
    audio_json.write_text(
        audio_analysis.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    shots_json.write_text(
        catalog.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    if json_out:
        typer.echo(
            json.dumps(
                {
                    "audio_json": str(audio_json),
                    "shots_json": str(shots_json),
                    "source_video": str(raw_video),
                    "render_video": str(render_video),
                    "audio_wav": str(wav_path),
                    "sfx_wav": str(sfx_wav) if sfx_wav else None,
                },
                indent=2,
            )
        )


@app.command()
def recommend(
    video: Annotated[str, typer.Option("--video", help="Video file or URL.")],
    vibe: Annotated[str, typer.Option("--vibe", help="Director intent.")],
    engine: Annotated[EngineType, typer.Option("--engine")] = EngineType.GEMINI,
    count: Annotated[int, typer.Option("--count", min=1, max=15)] = 5,
    gemini_model: Annotated[
        str, typer.Option("--gemini-model")
    ] = "gemini-3.8-flash",
    local_url: Annotated[
        str, typer.Option("--local-url")
    ] = "http://127.0.0.1:11434",
    local_model: Annotated[str, typer.Option("--local-model")] = "gemma4:e4b",
    allow_remote_gemma: _AllowRemoteGemmaOpt = False,
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path(
        ".cinecut_cache"
    ),
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Analyze video rhythm and recommend fitting songs + ytsearch queries."""
    try:
        raw_video = resolve_media_source(video, cache_dir, kind="video")
        render_video, media_info = prepare_video(
            raw_video, cache_dir, use_cache=not no_cache
        )
        raw_info = (
            media_info if render_video == raw_video else probe_media(raw_video)
        )
        catalog = index_video_shots(
            render_video,
            media_info.fps,
            cache_dir,
            has_audio=raw_info.has_audio,
            use_cache=not no_cache,
        )
    except (FileNotFoundError, IngestError, MissingExtraError) as exc:
        typer.echo(f"Ingest/analysis error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        backend = _build_backend(
            engine,
            local_url,
            local_model,
            gemini_model,
            allow_remote_gemma=allow_remote_gemma,
        )
        rec_list = backend.recommend_songs(catalog, vibe, count=count)
    except AIBackendError as exc:
        typer.echo(f"Recommendation error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if json_out:
        typer.echo(rec_list.model_dump_json(indent=2))
        return

    table = Table(title="cinecut song recommendations")
    table.add_column("#")
    table.add_column("Track")
    table.add_column("BPM")
    table.add_column("Fit Reason")
    table.add_column("Audio Query (--audio)")
    for idx, rec in enumerate(rec_list.recommendations, start=1):
        table.add_row(
            str(idx),
            f"{rec.artist} - {rec.title}",
            str(rec.target_bpm),
            rec.fit_reason,
            rec.yt_search_query,
        )
    console.print(table)


@app.command()
def script(
    video: Annotated[str, typer.Option("--video", help="Video file or URL.")],
    audio: Annotated[str, typer.Option("--audio", help="Audio file or URL.")],
    vibe: Annotated[str, typer.Option("--vibe", help="Director intent.")],
    engine: Annotated[EngineType, typer.Option("--engine")] = EngineType.GEMINI,
    stems: Annotated[bool, typer.Option("--stems")] = False,
    audio_start: Annotated[float | None, typer.Option("--audio-start")] = None,
    duration: Annotated[float, typer.Option("--duration", min=0.25)] = 45.0,
    full_audio: Annotated[bool, typer.Option("--full-audio")] = False,
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path(
        ".cinecut_cache"
    ),
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
    out: Annotated[Path, typer.Option("--out")] = Path("edit_script.json"),
    gemini_model: Annotated[
        str, typer.Option("--gemini-model")
    ] = "gemini-3.8-flash",
    local_url: Annotated[
        str, typer.Option("--local-url")
    ] = "http://127.0.0.1:11434",
    local_model: Annotated[str, typer.Option("--local-model")] = "gemma4:e4b",
    allow_remote_gemma: _AllowRemoteGemmaOpt = False,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Write a narrative EditScript storyboard before directing cuts."""
    try:
        raw_video = resolve_media_source(video, cache_dir, kind="video")
        raw_audio = resolve_media_source(audio, cache_dir, kind="audio")
        render_video, media_info = prepare_video(
            raw_video, cache_dir, use_cache=not no_cache
        )
        raw_info = (
            media_info if render_video == raw_video else probe_media(raw_video)
        )
        wav_path = prepare_audio(raw_audio, cache_dir, use_cache=not no_cache)
        audio_analysis = analyze_audio(
            wav_path,
            target_duration_ms=round(duration * 1000),
            audio_start_ms=(
                round(audio_start * 1000) if audio_start is not None else None
            ),
            full_audio=full_audio,
            use_stems=stems,
        )
        catalog = index_video_shots(
            render_video,
            media_info.fps,
            cache_dir,
            has_audio=raw_info.has_audio,
            use_cache=not no_cache,
        )
    except (FileNotFoundError, IngestError, MissingExtraError) as exc:
        typer.echo(f"Ingest/analysis error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        backend = _build_backend(
            engine,
            local_url,
            local_model,
            gemini_model,
            allow_remote_gemma=allow_remote_gemma,
        )
        edit_script = backend.generate_script(audio_analysis, catalog, vibe)
    except AIBackendError as exc:
        typer.echo(f"Script error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        edit_script.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    if json_out:
        typer.echo(edit_script.model_dump_json(indent=2))
        return
    _print_edit_script(edit_script, console)
    console.print(f"[green]Saved[/green] {out}")


@app.command()
def plan(
    audio_json: Annotated[Path, typer.Option("--audio-json")],
    shots_json: Annotated[Path, typer.Option("--shots-json")],
    source_video: Annotated[Path, typer.Option("--source-video")],
    render_video: Annotated[Path, typer.Option("--render-video")],
    audio_wav: Annotated[Path, typer.Option("--audio-wav")],
    vibe: Annotated[str, typer.Option("--vibe")],
    engine: Annotated[EngineType, typer.Option("--engine")] = EngineType.GEMINI,
    fps: Annotated[int, typer.Option("--fps", min=1, max=120)] = 30,
    aspect: Annotated[
        AspectPreset, typer.Option("--aspect")
    ] = AspectPreset.AUTO,
    framing: Annotated[
        FramingMode, typer.Option("--framing")
    ] = FramingMode.AUTO,
    grade: Annotated[GradePreset, typer.Option("--grade")] = GradePreset.AUTO,
    sfx_wav: Annotated[Path | None, typer.Option("--sfx-wav")] = None,
    sfx_mix: Annotated[str, typer.Option("--sfx-mix")] = "auto",
    gemini_model: Annotated[
        str, typer.Option("--gemini-model")
    ] = "gemini-3.8-flash",
    local_url: Annotated[
        str, typer.Option("--local-url")
    ] = "http://127.0.0.1:11434",
    local_model: Annotated[str, typer.Option("--local-model")] = "gemma4:e4b",
    allow_remote_gemma: _AllowRemoteGemmaOpt = False,
    script_in: Annotated[
        Path | None,
        typer.Option("--script", help="Optional EditScript JSON to follow."),
    ] = None,
    two_pass: Annotated[
        bool,
        typer.Option(
            "--two-pass", help="Split Scriptwriter and Director calls."
        ),
    ] = False,
    out_json: Annotated[Path, typer.Option("--out-json")] = Path(
        "timeline.json"
    ),
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Generate and deterministically validate an EditTimeline JSON."""
    parsed_sfx_mix = _parse_sfx_mix(sfx_mix)
    try:
        audio_analysis = AudioAnalysis.model_validate_json(
            audio_json.read_text(encoding="utf-8")
        )
        catalog = ShotCatalog.model_validate_json(
            shots_json.read_text(encoding="utf-8")
        )
        if catalog.active_crop is not None:
            src_w, src_h = catalog.active_crop.w, catalog.active_crop.h
        elif (
            aspect in (AspectPreset.AUTO, AspectPreset.NATIVE)
            or framing == FramingMode.AUTO
        ):
            src_info = probe_media(render_video)
            src_w, src_h = src_info.width, src_info.height
        else:
            src_w, src_h = 16, 9
    except (OSError, ValidationError, ValueError, IngestError) as exc:
        typer.echo(f"Input error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        backend = _build_backend(
            engine,
            local_url,
            local_model,
            gemini_model,
            allow_remote_gemma=allow_remote_gemma,
        )
        loaded_script = _load_or_build_script(
            backend,
            audio_analysis,
            catalog,
            vibe,
            script_path=script_in,
            two_pass=two_pass,
        )
        draft = backend.generate_draft(
            audio_analysis, catalog, vibe, script=loaded_script
        )
        ai_aspect = (
            draft.script.recommended_aspect
            if draft.script is not None
            else None
        )
        width, height, resolved_framing = resolve_output_spec(
            aspect, framing, src_w, src_h, ai_aspect=ai_aspect
        )
        timeline = solve_timeline(
            draft,
            audio_analysis,
            catalog,
            source_video_path=source_video,
            render_video_path=render_video,
            audio_path=audio_wav,
            target_fps=RationalFPS(num=fps, den=1),
            width=width,
            height=height,
            framing=resolved_framing,
            grade=grade,
            sfx_audio_path=sfx_wav,
            sfx_mix=parsed_sfx_mix,
        )
    except (OSError, ValidationError, AIBackendError, PlannerError) as exc:
        typer.echo(f"Planning error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        timeline.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    if json_out:
        typer.echo(json.dumps({"timeline_json": str(out_json)}, indent=2))


@app.command()
def render(
    timeline_json: Annotated[Path, typer.Option("--timeline-json")],
    out: Annotated[Path, typer.Option("--out")] = Path("cinecut_edit.mp4"),
    otio_out: Annotated[Path, typer.Option("--otio")] = Path(
        "cinecut_edit.otio"
    ),
    dry_run_ffmpeg: Annotated[bool, typer.Option("--dry-run-ffmpeg")] = False,
    videotoolbox: Annotated[bool, typer.Option("--videotoolbox")] = False,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Render MP4 via FFmpeg and export an editable .otio timeline."""
    try:
        timeline = EditTimeline.model_validate_json(
            timeline_json.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError, ValueError) as exc:
        typer.echo(f"Input error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        cmd = render_timeline(
            timeline,
            out,
            dry_run=dry_run_ffmpeg,
            videotoolbox=videotoolbox,
        )
        otio_path = export_otio(timeline, otio_out)
    except CompositorError as exc:
        typer.echo(f"Render error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if json_out:
        typer.echo(
            json.dumps(
                {
                    "mp4": str(out),
                    "otio": str(otio_path),
                    "dry_run": dry_run_ffmpeg,
                    "ffmpeg_cmd": cmd,
                },
                indent=2,
            )
        )


@app.command()
def edit(
    video: Annotated[str, typer.Option("--video", help="Video file or URL.")],
    audio: Annotated[str, typer.Option("--audio", help="Audio file or URL.")],
    vibe: Annotated[str, typer.Option("--vibe", help="Director intent.")],
    engine: Annotated[EngineType, typer.Option("--engine")] = EngineType.GEMINI,
    stems: Annotated[bool, typer.Option("--stems")] = False,
    audio_start: Annotated[float | None, typer.Option("--audio-start")] = None,
    duration: Annotated[float, typer.Option("--duration", min=0.25)] = 45.0,
    full_audio: Annotated[bool, typer.Option("--full-audio")] = False,
    fps: Annotated[int, typer.Option("--fps", min=1, max=120)] = 30,
    aspect: Annotated[
        AspectPreset, typer.Option("--aspect", help="Output aspect preset.")
    ] = AspectPreset.AUTO,
    framing: Annotated[
        FramingMode, typer.Option("--framing")
    ] = FramingMode.AUTO,
    grade: Annotated[
        GradePreset, typer.Option("--grade", help="Color grade preset.")
    ] = GradePreset.AUTO,
    sfx_mix: Annotated[
        str, typer.Option("--sfx-mix", help="SFX mix ('auto' or 0.0-1.0).")
    ] = "auto",
    out: Annotated[Path, typer.Option("--out")] = Path("cinecut_edit.mp4"),
    otio_out: Annotated[Path, typer.Option("--otio")] = Path(
        "cinecut_edit.otio"
    ),
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path(
        ".cinecut_cache"
    ),
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
    dry_run_ffmpeg: Annotated[bool, typer.Option("--dry-run-ffmpeg")] = False,
    videotoolbox: Annotated[bool, typer.Option("--videotoolbox")] = False,
    gemini_model: Annotated[
        str, typer.Option("--gemini-model")
    ] = "gemini-3.8-flash",
    local_url: Annotated[
        str, typer.Option("--local-url")
    ] = "http://127.0.0.1:11434",
    local_model: Annotated[str, typer.Option("--local-model")] = "gemma4:e4b",
    allow_remote_gemma: _AllowRemoteGemmaOpt = False,
    script_in: Annotated[
        Path | None,
        typer.Option("--script", help="Optional EditScript JSON to follow."),
    ] = None,
    two_pass: Annotated[
        bool,
        typer.Option(
            "--two-pass", help="Split Scriptwriter and Director calls."
        ),
    ] = False,
    subject: Annotated[
        str | None,
        typer.Option(
            "--subject",
            help="Optional focal subject lock (e.g. 'Kylian Mbappe').",
        ),
    ] = None,
    allow_mismatch: Annotated[
        bool,
        typer.Option(
            "--allow-mismatch",
            help="Continue even if VideoBrief flags wrong source footage.",
        ),
    ] = False,
    sfx_hits: Annotated[
        bool,
        typer.Option(
            "--sfx-hits/--no-sfx-hits",
            help="Synthesize risers, drop impacts, and transition whooshes.",
        ),
    ] = True,
    text_overlays: Annotated[
        bool,
        typer.Option(
            "--text-overlays/--no-text-overlays",
            help="Enable situational AI text callouts.",
        ),
    ] = True,
    hook_title: Annotated[
        str | None,
        typer.Option(
            "--hook-title",
            help="Override opening hook overlay text.",
        ),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json")] = False,
    quiet: Annotated[bool, typer.Option("--quiet")] = False,
    verbose: Annotated[bool, typer.Option("--verbose")] = False,
) -> None:
    """Run the full end-to-end cinecut editing pipeline."""
    parsed_sfx_mix = _parse_sfx_mix(sfx_mix)
    err_console = Console(stderr=True)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=err_console,
        transient=True,
        disable=quiet or json_out,
    ) as progress:
        task_id = progress.add_task("Resolving media sources...", total=8)
        try:
            raw_video = resolve_media_source(
                video, cache_dir, kind="video", subject=subject, vibe=vibe
            )
            raw_audio = resolve_media_source(audio, cache_dir, kind="audio")
            source_meta = load_source_meta(raw_video)
            src_title = str(source_meta.get("title") or "")
            if src_title and not quiet and not json_out:
                err_console.print(f"[dim][cinecut] Video: {src_title}[/dim]")

            progress.update(
                task_id, advance=1, description="Preparing video & audio..."
            )
            render_video, media_info = prepare_video(
                raw_video, cache_dir, use_cache=not no_cache
            )
            raw_info = (
                media_info
                if render_video == raw_video
                else probe_media(raw_video)
            )
            sfx_wav = (
                prepare_video_sfx(
                    raw_video, raw_info, cache_dir, use_cache=not no_cache
                )
                if (parsed_sfx_mix == "auto" or parsed_sfx_mix > 0.0)
                else None
            )
            wav_path = prepare_audio(
                raw_audio, cache_dir, use_cache=not no_cache
            )
            progress.update(
                task_id,
                advance=1,
                description="Analyzing musical beats & structure...",
            )
            audio_analysis = analyze_audio(
                wav_path,
                target_duration_ms=round(duration * 1000),
                audio_start_ms=(
                    round(audio_start * 1000)
                    if audio_start is not None
                    else None
                ),
                full_audio=full_audio,
                use_stems=stems,
            )
        except (
            FileNotFoundError,
            IngestError,
            MissingExtraError,
        ) as exc:
            progress.stop()
            typer.echo(f"Ingest/analysis error: {exc}", err=True)
            raise typer.Exit(code=1) from exc

        try:
            progress.update(
                task_id,
                advance=1,
                description=f"Scouting whole video ({engine.value})...",
            )
            backend = _build_backend(
                engine,
                local_url,
                local_model,
                gemini_model,
                allow_remote_gemma=allow_remote_gemma,
            )
            video_brief = scout_video(
                render_video,
                media_info.fps,
                media_info.duration_ms,
                cache_dir,
                backend,
                vibe=vibe,
                source_title=src_title,
                subject=subject,
                use_cache=not no_cache,
            )
            if not quiet and not json_out:
                err_console.print(
                    f"[cyan][cinecut] Brief:[/cyan] {video_brief.summary}"
                )
            if not video_brief.matches_intent and not allow_mismatch:
                progress.stop()
                reason = video_brief.mismatch_reason or (
                    "Source footage does not match requested subject/vibe."
                )
                typer.echo(
                    f"Video mismatch ({src_title or raw_video.name}): {reason} "
                    "Pass --allow-mismatch to override.",
                    err=True,
                )
                raise typer.Exit(code=1)

            progress.update(
                task_id,
                advance=1,
                description="Indexing shots & keyframes...",
            )
            catalog = index_video_shots(
                render_video,
                media_info.fps,
                cache_dir,
                has_audio=raw_info.has_audio,
                use_cache=not no_cache,
                focus_windows=video_brief.focus_windows or None,
            )
            src_w = (
                catalog.active_crop.w
                if catalog.active_crop is not None
                else media_info.width
            )
            src_h = (
                catalog.active_crop.h
                if catalog.active_crop is not None
                else media_info.height
            )
            if verbose and not quiet and not json_out:
                err_console.print(
                    f"[dim][cinecut] BPM={audio_analysis.bpm:.1f}, "
                    f"shots={len(catalog.shots)}, proxy={render_video}[/dim]"
                )

            progress.update(
                task_id,
                advance=1,
                description=f"Planning edit ({engine.value})...",
            )
            loaded_script = _load_or_build_script(
                backend,
                audio_analysis,
                catalog,
                vibe,
                script_path=script_in,
                two_pass=two_pass,
                brief=video_brief,
                subject=subject,
            )
            draft = backend.generate_draft(
                audio_analysis,
                catalog,
                vibe,
                script=loaded_script,
                brief=video_brief,
                subject=subject,
            )
            ai_aspect = (
                draft.script.recommended_aspect
                if draft.script is not None
                else None
            )
            if ai_aspect in (
                None,
                AspectPreset.AUTO,
            ) and video_brief.recommended_framing_strategy in (
                FramingStrategy.NATIVE_WIDE,
                FramingStrategy.DYNAMIC_EXPAND,
            ):
                ai_aspect = AspectPreset.NATIVE
            width, height, resolved_framing = resolve_output_spec(
                aspect, framing, src_w, src_h, ai_aspect=ai_aspect
            )
            progress.update(
                task_id, advance=1, description="Solving timeline & A/V sync..."
            )
            timeline = solve_timeline(
                draft,
                audio_analysis,
                catalog,
                source_video_path=raw_video,
                render_video_path=render_video,
                audio_path=wav_path,
                target_fps=RationalFPS(num=fps, den=1),
                width=width,
                height=height,
                framing=resolved_framing,
                grade=grade,
                sfx_audio_path=sfx_wav,
                sfx_mix=parsed_sfx_mix,
                enable_sfx_hits=sfx_hits,
                enable_text_overlays=text_overlays,
                hook_title_override=hook_title,
            )
            if timeline.hit_events:
                hit_wav = synthesize_hit_sfx_track(
                    timeline.hit_events,
                    timeline.audio_duration_ms,
                    cache_dir / "hit_sfx.wav",
                )
                if hit_wav is not None:
                    timeline = timeline.model_copy(
                        update={"hit_sfx_path": str(hit_wav)}
                    )
        except (
            OSError,
            ValidationError,
            AIBackendError,
            PlannerError,
        ) as exc:
            progress.stop()
            typer.echo(f"Planning error: {exc}", err=True)
            raise typer.Exit(code=2) from exc

        cache_dir.mkdir(parents=True, exist_ok=True)
        brief_json_path = cache_dir / "video_brief.json"
        brief_json_path.write_text(
            video_brief.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        script_json_path: Path | None = None
        if timeline.script is not None:
            script_json_path = cache_dir / "script.json"
            script_json_path.write_text(
                timeline.script.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
        timeline_json = cache_dir / "timeline.json"
        timeline_json.write_text(
            timeline.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

        try:
            progress.update(
                task_id,
                advance=1,
                description=f"Rendering {width}x{height} MP4 & .otio...",
            )
            cmd = render_timeline(
                timeline,
                out,
                script_path=cache_dir / "render.ffscript",
                dry_run=dry_run_ffmpeg,
                videotoolbox=videotoolbox,
            )
            otio_path = export_otio(timeline, otio_out)
            progress.update(task_id, advance=1, description="Done")
        except CompositorError as exc:
            progress.stop()
            typer.echo(f"Render error: {exc}", err=True)
            raise typer.Exit(code=3) from exc

    if json_out:
        typer.echo(
            json.dumps(
                {
                    "mp4": str(out),
                    "otio": str(otio_path),
                    "timeline_json": str(timeline_json),
                    "script_json": (
                        str(script_json_path) if script_json_path else None
                    ),
                    "clips": len(timeline.clips),
                    "duration_ms": timeline.audio_duration_ms,
                    "width": width,
                    "height": height,
                    "grade": timeline.grade.value,
                    "sfx_mix": timeline.sfx_mix,
                    "dry_run": dry_run_ffmpeg,
                    "ffmpeg_cmd": cmd,
                },
                indent=2,
            )
        )
    elif not quiet:
        if timeline.script is not None:
            _print_edit_script(timeline.script, console)
        console.print(
            f"[green]Rendered[/green] {out} ({len(timeline.clips)} clips, "
            f"{timeline.audio_duration_ms}ms) + {otio_path}"
        )
