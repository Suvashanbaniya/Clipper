"""FFmpeg-based mono 16kHz WAV audio extraction for Whisper."""

from pathlib import Path
import subprocess
from typing import Any

from video_analyzer import inspect_video


def extract_audio(video_path: str, audio_path: str) -> dict[str, Any]:
    """Extract a 16kHz mono PCM WAV track from a video file."""
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    info = inspect_video(str(src))
    if not info.get("audio_available"):
        raise ValueError(f"Video has no audio stream: {video_path}")

    dst = Path(audio_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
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
            f"Audio extraction failed: {stderr or 'Check the video file.'}"
        ) from error

    if not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError("Audio extraction produced an empty file.")

    return {
        "status": "success",
        "audio_path": str(dst),
        "message": "Audio extracted successfully!",
    }
