"""Automatic SRT/ASS subtitle generation and FFmpeg subtitle burning for vertical shorts."""

from pathlib import Path
import subprocess
from typing import Any

from config.settings import get_settings


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _format_ass_timestamp(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hours, rem = divmod(cs_total, 3600_00)
    minutes, rem = divmod(rem, 60_00)
    secs, centis = divmod(rem, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\n", "\\N")
    )


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a Windows or POSIX file path for FFmpeg's libass filter option."""
    posix = str(path.resolve()).replace("\\", "/")
    posix = posix.replace(":", "\\:").replace("'", "\\'")
    return posix


def build_clip_subtitle_cues(
    segments: list[dict[str, Any]],
    clip_start: float,
    clip_end: float,
    *,
    words_per_line: int = 5,
    max_chars_per_cue: int = 34,
    max_gap_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    """
    Slice transcript segments into clip-relative mobile-friendly subtitle cues.

    Uses word-level timestamps when available, falling back to proportional word timing.
    """
    cues: list[dict[str, Any]] = []
    clip_duration = max(0.0, clip_end - clip_start)
    if clip_duration <= 0:
        return cues

    word_events: list[dict[str, Any]] = []

    for seg in segments:
        seg_start = float(seg.get("start", 0.0))
        seg_end = float(seg.get("end", 0.0))
        if seg_end <= clip_start or seg_start >= clip_end:
            continue

        raw_words = seg.get("words") or []
        if raw_words:
            for w in raw_words:
                w_text = str(w.get("word", "")).strip()
                if not w_text:
                    continue
                w_start = max(clip_start, float(w.get("start", seg_start)))
                w_end = min(clip_end, float(w.get("end", seg_end)))
                if w_end <= w_start:
                    continue
                word_events.append(
                    {
                        "word": w_text,
                        "start": w_start - clip_start,
                        "end": w_end - clip_start,
                    }
                )
        else:
            words = str(seg.get("text", "")).strip().split()
            if not words:
                continue
            ov_start = max(clip_start, seg_start)
            ov_end = min(clip_end, seg_end)
            span = max(0.2, ov_end - ov_start)
            step = span / len(words)
            for idx, word_text in enumerate(words):
                word_events.append(
                    {
                        "word": word_text,
                        "start": (ov_start - clip_start) + idx * step,
                        "end": (ov_start - clip_start) + (idx + 1) * step,
                    }
                )

    if not word_events:
        return cues

    current_group: list[dict[str, Any]] = []
    current_chars = 0

    for event in word_events:
        word_len = len(event["word"])
        would_exceed_words = len(current_group) >= words_per_line
        would_exceed_chars = current_group and (current_chars + 1 + word_len > max_chars_per_cue)
        has_silence_gap = current_group and ((event["start"] - current_group[-1]["end"]) > max_gap_seconds)

        if current_group and (would_exceed_words or would_exceed_chars or has_silence_gap):
            cues.append(
                {
                    "start": round(current_group[0]["start"], 3),
                    "end": round(max(current_group[-1]["end"], current_group[0]["start"] + 0.25), 3),
                    "text": " ".join(item["word"] for item in current_group),
                }
            )
            current_group = []
            current_chars = 0

        current_group.append(event)
        current_chars += word_len + (1 if current_chars > 0 else 0)

    if current_group:
        cues.append(
            {
                "start": round(current_group[0]["start"], 3),
                "end": round(
                    min(clip_duration, max(current_group[-1]["end"], current_group[0]["start"] + 0.25)),
                    3,
                ),
                "text": " ".join(item["word"] for item in current_group),
            }
        )

    return cues


def write_srt(cues: list[dict[str, Any]], srt_path: str | Path) -> Path:
    """Write subtitle cues to an SRT file."""
    dst = Path(srt_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(
            f"{_format_srt_timestamp(cue['start'])} --> {_format_srt_timestamp(cue['end'])}"
        )
        lines.append(str(cue["text"]).strip())
        lines.append("")
    dst.write_text("\n".join(lines), encoding="utf-8")
    return dst


def write_ass(
    cues: list[dict[str, Any]],
    ass_path: str | Path,
    *,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    font_name: str | None = None,
    font_size: int | None = None,
    margin_v: int | None = None,
) -> Path:
    """Write subtitle cues to a mobile-styled ASS subtitle file."""
    settings = get_settings()
    chosen_font = font_name or settings.subtitle_font
    chosen_size = font_size or settings.subtitle_font_size
    chosen_margin_v = margin_v if margin_v is not None else settings.subtitle_margin_v

    dst = Path(ass_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    # BorderStyle=3 uses an opaque rounded/box background behind bold white text for high contrast
    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {play_res_x}",
            f"PlayResY: {play_res_y}",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            (
                f"Style: Default,{chosen_font},{chosen_size},&H00FFFFFF,&H0000FFFF,"
                f"&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,4,2,2,60,60,{chosen_margin_v},1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events = [
        (
            f"Dialogue: 0,{_format_ass_timestamp(cue['start'])},"
            f"{_format_ass_timestamp(cue['end'])},Default,,0,0,0,,{_escape_ass_text(cue['text'])}"
        )
        for cue in cues
    ]

    dst.write_text(header + "\n" + "\n".join(events) + "\n", encoding="utf-8")
    return dst


def generate_subtitles_for_clip(
    segments: list[dict[str, Any]],
    clip_start: float,
    clip_end: float,
    output_stem: str | Path,
    *,
    words_per_line: int | None = None,
    font_name: str | None = None,
    font_size: int | None = None,
    margin_v: int | None = None,
) -> dict[str, Any]:
    """Generate both SRT and ASS subtitle files for a clip."""
    settings = get_settings()
    stem = Path(output_stem)
    cues = build_clip_subtitle_cues(
        segments,
        clip_start,
        clip_end,
        words_per_line=words_per_line or settings.subtitle_words_per_line,
    )
    srt_path = write_srt(cues, stem.with_suffix(".srt"))
    ass_path = write_ass(
        cues,
        stem.with_suffix(".ass"),
        play_res_x=settings.output_width,
        play_res_y=settings.output_height,
        font_name=font_name,
        font_size=font_size,
        margin_v=margin_v,
    )
    return {
        "cues_count": len(cues),
        "srt_path": str(srt_path),
        "ass_path": str(ass_path),
        "cues": cues,
    }


def burn_subtitles(
    video_path: str | Path,
    subtitle_path: str | Path,
    output_path: str | Path,
    *,
    crf: int | None = None,
    preset: str | None = None,
) -> dict[str, Any]:
    """Burn an ASS or SRT subtitle file into an MP4 video via FFmpeg."""
    settings = get_settings()
    src = Path(video_path)
    sub = Path(subtitle_path)
    dst = Path(output_path)

    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    if not sub.is_file():
        raise FileNotFoundError(f"Subtitle file not found: {sub}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    escaped_sub = _escape_ffmpeg_filter_path(sub)
    filter_expr = f"ass='{escaped_sub}'" if sub.suffix.lower() == ".ass" else f"subtitles='{escaped_sub}'"

    command = [
        "ffmpeg",
        "-i",
        str(src),
        "-vf",
        filter_expr,
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        preset or settings.video_preset,
        "-crf",
        str(crf if crf is not None else settings.video_crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        "-y",
        str(dst),
    ]

    try:
        subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        stderr = (error.stderr or "").strip()[-1500:]
        raise RuntimeError(f"Subtitle burning failed: {stderr}") from error

    if not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError("Subtitle burning produced an empty output file.")

    return {
        "status": "success",
        "output_path": str(dst),
        "subtitle_path": str(sub),
        "message": "Subtitles burned into video successfully!",
    }
