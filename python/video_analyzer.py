"""FFprobe-based video inspection module."""

from fractions import Fraction
import json
from pathlib import Path
import subprocess
from typing import Any


def _parse_fps(frame_rate_str: str | None) -> float:
    """Convert an FFprobe fraction string (e.g., '30000/1001') into a float FPS."""
    if not frame_rate_str or frame_rate_str == "0/0":
        return 0.0
    try:
        return round(float(Fraction(frame_rate_str)), 3)
    except (ValueError, ZeroDivisionError):
        return 0.0


def inspect_video(video_path: str) -> dict[str, Any]:
    """Inspect a video file with FFprobe and return normalized metadata."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        (
            "format=duration,size:"
            "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,"
            "duration,sample_rate,channels"
        ),
        "-of",
        "json",
        str(path),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        stderr = (error.stderr or "").strip()
        raise RuntimeError(
            f"FFprobe could not inspect the video: {stderr or 'Check the file.'}"
        ) from error

    video_data = json.loads(result.stdout or "{}")
    streams = video_data.get("streams", [])
    fmt = video_data.get("format", {})

    video_stream = next(
        (s for s in streams if s.get("codec_type") == "video"),
        None,
    )
    audio_stream = next(
        (s for s in streams if s.get("codec_type") == "audio"),
        None,
    )

    if video_stream is None:
        raise ValueError("No video stream found")

    raw_duration = fmt.get("duration") or video_stream.get("duration")
    if raw_duration is None:
        raise ValueError("Could not determine video duration")
    duration = float(raw_duration)
    if duration <= 0:
        raise ValueError("Video duration must be greater than zero")

    raw_size = fmt.get("size")
    size_bytes = int(raw_size) if raw_size is not None else path.stat().st_size

    avg_fps = _parse_fps(video_stream.get("avg_frame_rate"))
    r_fps = _parse_fps(video_stream.get("r_frame_rate"))
    fps = avg_fps if avg_fps > 0 else r_fps

    return {
        "duration": duration,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "width": int(video_stream["width"]),
        "height": int(video_stream["height"]),
        "frame_rate": video_stream.get("r_frame_rate", "0/0"),
        "fps": fps if fps > 0 else 30.0,
        "video_codec": video_stream.get("codec_name"),
        "audio_available": audio_stream is not None,
        "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
        "audio_sample_rate": (
            int(audio_stream["sample_rate"])
            if audio_stream and audio_stream.get("sample_rate")
            else None
        ),
        "audio_channels": (
            int(audio_stream["channels"])
            if audio_stream and audio_stream.get("channels") is not None
            else None
        ),
    }
