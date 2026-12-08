"""FFmpeg-based clip extraction with accurate timestamps and H.264/AAC encoding."""

from pathlib import Path
import subprocess
from typing import Any

from config.settings import get_settings


def extract_clip(
    video_path: str,
    start_time: float,
    end_time: float,
    output_path: str,
    *,
    crf: int = 19,
    preset: str = "fast",
) -> dict[str, Any]:
    """Extract a time-bounded clip from a video file using FFmpeg."""
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    start = float(start_time)
    end = float(end_time)
    if start < 0:
        raise ValueError(f"start_time must be >= 0, got {start}")
    if end <= start:
        raise ValueError(f"end_time ({end}) must be greater than start_time ({start})")

    duration = end - start
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    chosen_crf = crf if crf is not None else settings.video_crf

    command = [
        "ffmpeg",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(src),
        "-t",
        f"{duration:.3f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(chosen_crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-avoid_negative_ts",
        "make_zero",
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
        raise RuntimeError(
            f"Failed to create video clip: {stderr or 'Check the input video.'}"
        ) from error

    if not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError("Clip extraction produced an empty output file.")

    return {
        "status": "success",
        "output_path": str(dst),
        "duration": round(duration, 2),
        "message": "Video clip created successfully!",
    }
