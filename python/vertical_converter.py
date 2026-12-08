"""FFmpeg vertical 9:16 fallback converter with configurable FPS and quality."""

from fractions import Fraction
import json
from pathlib import Path
import subprocess
from typing import Any

from config.settings import get_settings


def get_video_fps(input_path: str) -> float:
    """Read a video's FPS using FFprobe."""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate,r_frame_rate",
        "-of",
        "json",
        str(input_path),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
        )
        video_data = json.loads(result.stdout or "{}")
        stream = video_data["streams"][0]
        fps_value = stream.get("avg_frame_rate", "0/0")
        if fps_value == "0/0":
            fps_value = stream.get("r_frame_rate", "0/0")
        return float(Fraction(fps_value))
    except (subprocess.CalledProcessError, KeyError, ValueError, IndexError, ZeroDivisionError) as error:
        raise RuntimeError("Could not detect the video's frame rate.") from error


def convert_to_vertical(
    input_path: str,
    output_path: str,
    *,
    output_width: int | None = None,
    output_height: int | None = None,
    target_fps: int | None = None,
    interpolate_fps: bool = False,
) -> dict[str, Any]:
    """Center-crop and scale a video to 9:16 vertical MP4 using FFmpeg."""
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    width = output_width or settings.output_width
    height = output_height or settings.output_height
    original_fps = get_video_fps(str(src))

    video_filters = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1"
    )

    output_fps = original_fps
    if interpolate_fps and target_fps and original_fps < target_fps:
        video_filters += (
            f",minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
        )
        output_fps = float(target_fps)
    elif target_fps and target_fps > 0:
        video_filters += f",fps={target_fps}"
        output_fps = float(target_fps)

    command = [
        "ffmpeg",
        "-i",
        str(src),
        "-vf",
        video_filters,
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        settings.video_preset,
        "-crf",
        str(settings.video_crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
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
        stderr = (error.stderr or "").strip()[-2000:]
        raise RuntimeError(f"Vertical video conversion failed: {stderr}") from error

    if not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError("Vertical video conversion produced an empty file.")

    return {
        "status": "success",
        "output_path": str(dst),
        "original_fps": round(original_fps, 2),
        "output_fps": round(output_fps, 2),
        "interpolation_applied": bool(interpolate_fps and target_fps and original_fps < target_fps),
        "message": "Vertical video created successfully!",
    }
