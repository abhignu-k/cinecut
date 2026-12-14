"""FFmpeg filter_complex_script generator for rhythm-synced cinematic edits."""

from __future__ import annotations

import math

from cinecut.schemas import (
    EditTimeline,
    EffectType,
    FramingMode,
    GradePreset,
    TextOverlay,
    TextOverlayPosition,
    TextOverlayStyle,
    TransitionType,
)

_GRADE_FILTERS: dict[GradePreset, tuple[str, ...]] = {
    GradePreset.MOODY: (
        "eq=contrast=1.14:saturation=0.86:brightness=-0.04",
        "colorbalance=bs=0.04:rs=-0.02",
        "vignette=PI/5",
    ),
    GradePreset.WARM: (
        "eq=contrast=1.12:saturation=1.06:brightness=-0.02",
        "colorbalance=rs=0.06:gs=0.01:bs=-0.05",
        "vignette=PI/5",
    ),
    GradePreset.CRISP: (
        "eq=contrast=1.10:saturation=1.20:brightness=0.0",
        "vignette=PI/6",
    ),
    GradePreset.NONE: (),
}


def _atempo_chain(speed: float) -> list[str]:
    """Return a two-stage `atempo` chain covering speeds in `[0.25, 4.0]`."""
    if abs(speed - 1.0) <= 1e-4:
        return []
    stage = math.sqrt(speed)
    return [f"atempo={stage:.6f}", f"atempo={stage:.6f}"]


def _crop_x_expr(start_x: float, end_x: float | None, dst_dur_s: float) -> str:
    """Build static or time-varying FFmpeg horizontal crop expression."""
    if end_x is None or abs(end_x - start_x) < 0.02:
        return f"(iw-ow)*{start_x:.4f}"
    dur_s = max(0.05, dst_dur_s)
    delta = end_x - start_x
    return f"(iw-ow)*({start_x:.4f}+({delta:+.4f})*min(1\\,t/{dur_s:.4f}))"


def _escape_drawtext(text: str) -> str:
    """Escape text cleanly for FFmpeg `-filter_complex_script` `drawtext`."""
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace(",", "\\,")
        .replace(";", "\\;")
        .replace("%", "\\%")
    )


def _drawtext_filter(ov: TextOverlay, width: int, height: int) -> str:
    """Build timed FFmpeg `drawtext` filter for one situational overlay."""
    s_s = ov.dst_start_ms / 1000.0
    e_s = ov.dst_end_ms / 1000.0
    if ov.style == TextOverlayStyle.HOOK:
        size = max(24, round(min(width, height) * 0.08))
    elif ov.style == TextOverlayStyle.PUNCH:
        size = max(28, round(min(width, height) * 0.095))
    else:
        size = max(20, round(min(width, height) * 0.06))

    if ov.position == TextOverlayPosition.UPPER:
        y_expr = "h*0.14-text_h/2"
    elif ov.position == TextOverlayPosition.CENTER:
        y_expr = "(h-text_h)/2"
    else:
        y_expr = "h*0.80-text_h/2"

    alpha = (
        f"if(lt(t\\,{s_s + 0.14:.3f})\\,(t-{s_s:.3f})/0.14\\,"
        f"if(gt(t\\,{e_s - 0.14:.3f})\\,({e_s:.3f}-t)/0.14\\,1))"
    )
    txt = _escape_drawtext(ov.text)
    return (
        f"drawtext=text='{txt}':fontcolor=white:fontsize={size}:"
        f"borderw=4:bordercolor=black@0.85:shadowx=2:shadowy=2:"
        f"shadowcolor=black@0.7:alpha='{alpha}':"
        f"x=(w-text_w)/2:y={y_expr}:enable='between(t,{s_s:.3f},{e_s:.3f})'"
    )


def _append_aspect_expand_bars(
    lines: list[str],
    idx: int,
    src_label: str,
    out_label: str,
    *,
    width: int,
    height: int,
    fps_expr: str,
    dst_dur: float,
) -> None:
    """Overlay black matte bars sliding open over 0.35s for IMAX reveal."""
    if width > height:
        strip_w = min(width, max(2, (round(height * 9 / 16) // 2) * 2))
        bar_w = max(2, ((width - strip_w) // 4) * 2)
        if bar_w < 4 or bar_w * 2 >= width:
            lines.append(f"{src_label}settb=AVTB{out_label};")
            return
        lines.append(
            f"color=c=black:s={bar_w}x{height}:r={fps_expr}:d={dst_dur:.4f},"
            f"settb=AVTB[lbar{idx}];"
        )
        lines.append(
            f"color=c=black:s={bar_w}x{height}:r={fps_expr}:d={dst_dur:.4f},"
            f"settb=AVTB[rbar{idx}];"
        )
        lines.append(
            f"{src_label}[lbar{idx}]overlay="
            f"x='-{bar_w}*min(1,t/0.35)':y=0:shortest=1[ovl{idx}];"
        )
        lines.append(
            f"[ovl{idx}][rbar{idx}]overlay="
            f"x='(W-{bar_w})+{bar_w}*min(1,t/0.35)':y=0:shortest=1,"
            f"settb=AVTB{out_label};"
        )
        return

    scope_h = min(height, max(2, (round(width / 2.39) // 2) * 2))
    bar_h = max(2, ((height - scope_h) // 4) * 2)
    if bar_h < 4 or bar_h * 2 >= height:
        lines.append(f"{src_label}settb=AVTB{out_label};")
        return
    lines.append(
        f"color=c=black:s={width}x{bar_h}:r={fps_expr}:d={dst_dur:.4f},"
        f"settb=AVTB[tbar{idx}];"
    )
    lines.append(
        f"color=c=black:s={width}x{bar_h}:r={fps_expr}:d={dst_dur:.4f},"
        f"settb=AVTB[bbar{idx}];"
    )
    lines.append(
        f"{src_label}[tbar{idx}]overlay="
        f"x=0:y='-{bar_h}*min(1,t/0.35)':shortest=1[ovt{idx}];"
    )
    lines.append(
        f"[ovt{idx}][bbar{idx}]overlay="
        f"x=0:y='(H-{bar_h})+{bar_h}*min(1,t/0.35)':shortest=1,"
        f"settb=AVTB{out_label};"
    )


def build_filter_complex_script(timeline: EditTimeline) -> str:
    """Compile an `EditTimeline` into an FFmpeg filter_complex script.

    Args:
        timeline: Validated `EditTimeline` with contiguous `dst` spans.

    Returns:
        Multi-line FFmpeg script suitable for `-filter_complex_script`.
    """
    fps_expr = f"{timeline.target_fps.num}/{timeline.target_fps.den}"
    width = timeline.width - (timeline.width % 2)
    height = timeline.height - (timeline.height % 2)
    grade_filters = list(_GRADE_FILTERS.get(timeline.grade, ()))
    crop_prefix = (
        [f"crop={sc.w}:{sc.h}:{sc.x}:{sc.y}"]
        if (sc := timeline.source_crop) is not None
        else []
    )
    use_sfx = timeline.has_active_sfx()
    has_hits = timeline.hit_sfx_path is not None
    lines: list[str] = []
    video_labels: list[str] = []
    sfx_labels: list[str] = []

    for idx, clip in enumerate(timeline.clips):
        src_s = clip.src_start_ms / 1000.0
        src_e = clip.src_end_ms / 1000.0
        dst_dur = (clip.dst_end_ms - clip.dst_start_ms) / 1000.0
        label = f"[v{idx}]"
        video_labels.append(label)
        clip_framing = clip.framing or timeline.framing

        base: list[str] = [
            f"trim=start={src_s:.6f}:end={src_e:.6f}",
            f"setpts=(PTS-STARTPTS)/{clip.speed:.6f}",
            "scale=iw*sar:ih,setsar=1",
            *crop_prefix,
            *grade_filters,
        ]

        if clip.transition == TransitionType.FLASH:
            base.append("eq=brightness='0.45*max(0,1-t/0.12)':eval=frame")

        if clip_framing == FramingMode.VERTICAL_STRIP and width > height:
            strip_w = min(width, max(2, (round(height * 9 / 16) // 2) * 2))
            x_expr = _crop_x_expr(
                clip.crop_x_norm, clip.crop_x_end_norm, dst_dur
            )
            base.append(
                f"crop=w='min(iw,ih*{strip_w}/{height})':"
                f"h='min(ih,iw*{height}/{strip_w})':"
                f"x='{x_expr}':y='(ih-oh)/2'"
            )
            base.append(
                f"scale={strip_w}:{height}:flags=lanczos,setsar=1,"
                f"pad={width}:{height}:(ow-iw)/2:0:black,settb=AVTB"
            )
            lines.append(f"[0:v]{','.join(base)}{label};")
        elif clip_framing == FramingMode.SCOPE_239:
            scope_h = min(height, max(2, (round(width / 2.39) // 2) * 2))
            x_expr = _crop_x_expr(
                clip.crop_x_norm, clip.crop_x_end_norm, dst_dur
            )
            base.append(
                f"crop=w='min(iw,ih*{width}/{scope_h})':"
                f"h='min(ih,iw*{scope_h}/{width})':"
                f"x='{x_expr}':y='(ih-oh)/2'"
            )
            base.append(
                f"scale={width}:{scope_h}:flags=lanczos,setsar=1,"
                f"pad={width}:{height}:0:(oh-ih)/2:black,settb=AVTB"
            )
            lines.append(f"[0:v]{','.join(base)}{label};")
        elif clip_framing in (FramingMode.CROP, FramingMode.VERTICAL_STRIP):
            x_expr = _crop_x_expr(
                clip.crop_x_norm, clip.crop_x_end_norm, dst_dur
            )
            base.append(
                f"crop=w='min(iw,ih*{width}/{height})':"
                f"h='min(ih,iw*{height}/{width})':"
                f"x='{x_expr}':y='(ih-oh)/2'"
            )
            base.append(f"scale={width}:{height}:flags=lanczos,setsar=1")
            if clip.effect == EffectType.ZOOM_PUNCH:
                base.append(
                    "scale=w='iw*(1+0.12*max(0,1-t/0.22))':"
                    "h='ih*(1+0.12*max(0,1-t/0.22))':eval=frame:flags=lanczos"
                )
                base.append(
                    f"crop=w={width}:h={height}:"
                    "x='(iw-ow)/2':y='(ih-oh)/2',setsar=1"
                )
            if clip.effect == EffectType.ASPECT_EXPAND:
                pre_lbl = f"[pre{idx}]"
                base.append("settb=AVTB")
                lines.append(f"[0:v]{','.join(base)}{pre_lbl};")
                _append_aspect_expand_bars(
                    lines,
                    idx,
                    pre_lbl,
                    label,
                    width=width,
                    height=height,
                    fps_expr=fps_expr,
                    dst_dur=dst_dur,
                )
            else:
                base.append("settb=AVTB")
                lines.append(f"[0:v]{','.join(base)}{label};")
        elif clip_framing == FramingMode.CINEMA:
            base.append(
                f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
                "flags=lanczos,setsar=1"
            )
            base.append(
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,settb=AVTB"
            )
            lines.append(f"[0:v]{','.join(base)}{label};")
        else:
            # FramingMode.BLUR: fit full frame over darkened blurred backdrop.
            fg_lbl = f"[fg{idx}]"
            bg_lbl = f"[bg{idx}]"
            fgs_lbl = f"[fgs{idx}]"
            bgf_lbl = f"[bgf{idx}]"
            lines.append(f"[0:v]{','.join(base)},split=2{fg_lbl}{bg_lbl};")
            lines.append(
                f"{bg_lbl}crop=w='min(iw,ih*{width}/{height})':"
                f"h='min(ih,iw*{height}/{width})':"
                "x='(iw-ow)/2':y='(ih-oh)/2',"
                f"scale={width}:{height}:flags=bilinear,"
                "boxblur=25:2,eq=brightness=-0.28,setsar=1"
                f"{bgf_lbl};"
            )
            fg_scale = (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
                "flags=lanczos,scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1"
            )
            if clip.effect == EffectType.ZOOM_PUNCH:
                fg_scale += (
                    ",scale=w='iw*(1+0.08*max(0,1-t/0.22))':"
                    "h='ih*(1+0.08*max(0,1-t/0.22))':eval=frame:flags=lanczos"
                )
            lines.append(f"{fg_lbl}{fg_scale}{fgs_lbl};")
            if clip.effect == EffectType.ASPECT_EXPAND:
                pre_lbl = f"[pre{idx}]"
                lines.append(
                    f"{bgf_lbl}{fgs_lbl}overlay=(W-w)/2:(H-h)/2:shortest=1,"
                    f"settb=AVTB{pre_lbl};"
                )
                _append_aspect_expand_bars(
                    lines,
                    idx,
                    pre_lbl,
                    label,
                    width=width,
                    height=height,
                    fps_expr=fps_expr,
                    dst_dur=dst_dur,
                )
            else:
                lines.append(
                    f"{bgf_lbl}{fgs_lbl}overlay=(W-w)/2:(H-h)/2:shortest=1,"
                    f"settb=AVTB{label};"
                )

        if use_sfx:
            sfx_lbl = f"[as{idx}]"
            sfx_labels.append(sfx_lbl)
            sfx_chain = [
                f"atrim=start={src_s:.6f}:end={src_e:.6f}",
                "asetpts=PTS-STARTPTS",
                *_atempo_chain(clip.speed),
                "apad",
                f"atrim=0:{dst_dur:.6f}",
                f"volume={clip.sfx_gain:.4f}",
            ]
            if clip.sfx_gain > 0.0:
                fade_d = min(0.025, dst_dur / 4.0)
                fade_out = max(0.0, dst_dur - fade_d)
                sfx_chain.append(f"afade=t=in:st=0:d={fade_d:.6f}")
                sfx_chain.append(
                    f"afade=t=out:st={fade_out:.6f}:d={fade_d:.6f}"
                )
            lines.append(f"[2:a]{','.join(sfx_chain)}{sfx_lbl};")

    concat_in = "".join(video_labels)
    overlays = timeline.text_overlays
    v_concat_lbl = "[vbase]" if overlays else "[vout]"
    lines.append(
        f"{concat_in}concat=n={len(video_labels)}:v=1:a=0,"
        f"fps={fps_expr},settb=AVTB{v_concat_lbl};"
    )
    if overlays:
        draw_chain = ",".join(
            _drawtext_filter(ov, width, height) for ov in overlays
        )
        lines.append(f"{v_concat_lbl}{draw_chain},settb=AVTB[vout];")

    a_start = timeline.audio_start_ms / 1000.0
    a_dur = timeline.audio_duration_ms / 1000.0
    fade_in_d = min(0.15, a_dur / 3.0)
    fade_out_d = min(0.35, a_dur / 3.0)
    fade_out_st = max(0.0, a_dur - fade_out_d)
    multi_audio = use_sfx or has_hits
    music_out_lbl = "[amusic]" if multi_audio else "[aout]"
    music_sep = ";" if multi_audio else ""
    lines.append(
        f"[1:a]atrim=start={a_start:.6f}:duration={a_dur:.6f},"
        "asetpts=PTS-STARTPTS,"
        "loudnorm=I=-14:TP=-1.0:LRA=11,"
        f"apad,atrim=0:{a_dur:.6f},"
        f"afade=t=in:st=0:d={fade_in_d:.6f},"
        f"afade=t=out:st={fade_out_st:.6f}:d={fade_out_d:.6f}"
        f"{music_out_lbl}{music_sep}"
    )
    audio_buses: list[str] = ["[amusic]"]
    if use_sfx:
        sfx_in = "".join(sfx_labels)
        lines.append(
            f"{sfx_in}concat=n={len(sfx_labels)}:v=0:a=1,"
            f"apad,atrim=0:{a_dur:.6f}[asfx];"
        )
        audio_buses.append("[asfx]")
    if has_hits:
        hit_idx = 3 if use_sfx else 2
        lines.append(
            f"[{hit_idx}:a]asetpts=PTS-STARTPTS,apad,atrim=0:{a_dur:.6f}[ahits];"
        )
        audio_buses.append("[ahits]")
    if multi_audio:
        lines.append(
            f"{''.join(audio_buses)}amix=inputs={len(audio_buses)}:"
            "duration=first:normalize=0[aout]"
        )
    return "\n".join(lines) + "\n"
