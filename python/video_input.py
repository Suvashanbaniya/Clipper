"""Local video file and authorized YouTube URL input resolution."""

from pathlib import Path
import shutil
import subprocess
from typing import Any

from config.settings import get_settings
from url_processor import extract_video_id, normalize_youtube_url
from youtube_metadata import duration_to_seconds, get_video_metadata


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


def get_video_information(video_url: str) -> dict[str, Any]:
    """Accept a YouTube URL and return validated YouTube API metadata."""
    video_id = extract_video_id(video_url)
    metadata = get_video_metadata(video_id)
    metadata["duration_seconds"] = duration_to_seconds(metadata["duration"])
    return metadata


def download_authorized_youtube_video(
    video_url: str,
    output_dir: Path,
    *,
    authorized: bool = False,
) -> Path:
    """
    Download an authorized YouTube video using yt-dlp when explicitly permitted.

    Never bypasses DRM, authentication walls, or platform restrictions.
    """
    if not authorized:
        raise PermissionError(
            "External YouTube download requires explicit authorization (authorized=True)."
        )

    video_id = extract_video_id(video_url)
    canonical_url = normalize_youtube_url(video_url)
    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = output_dir / f"yt_{video_id}.mp4"

    if target_path.is_file() and target_path.stat().st_size > 0:
        return target_path

    yt_dlp_bin = shutil.which("yt-dlp")
    if yt_dlp_bin:
        cmd = [
            yt_dlp_bin,
            "-f",
            "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "--merge-output-format",
            "mp4",
            "-o",
            str(target_path),
            canonical_url,
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as error:
            stderr = (error.stderr or "").strip()[-1500:]
            raise RuntimeError(f"yt-dlp download failed: {stderr}") from error
    else:
        try:
            import yt_dlp  # type: ignore
        except ImportError as error:
            raise RuntimeError(
                "yt-dlp is not installed. Install yt-dlp or provide a local video file in input/movies/."
            ) from error

        ydl_opts = {
            "format": "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "merge_output_format": "mp4",
            "outtmpl": str(target_path),
            "quiet": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([canonical_url])

    if not target_path.is_file() or target_path.stat().st_size == 0:
        raise RuntimeError("Authorized YouTube download did not produce a valid MP4 file.")

    return target_path


def resolve_video_source(
    *,
    local_path: str | Path | None = None,
    youtube_url: str | None = None,
    authorized_url_download: bool = False,
) -> dict[str, Any]:
    """Resolve either a local movie file or an authorized YouTube URL into a local path."""
    settings = get_settings()

    if local_path:
        candidate = Path(local_path)
        if not candidate.is_file():
            candidate_in_input = settings.input_dir / Path(local_path).name
            if candidate_in_input.is_file():
                candidate = candidate_in_input
            else:
                raise FileNotFoundError(f"Local video file not found: {local_path}")

        if candidate.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported video file format: {candidate.suffix}")

        return {
            "source_type": "local",
            "video_path": str(candidate.resolve()),
            "title": candidate.stem,
            "metadata": None,
        }

    if youtube_url:
        video_id = extract_video_id(youtube_url)
        if not authorized_url_download:
            raise PermissionError(
                "External YouTube download requires explicit authorization (authorized_url_download=True)."
            )
        downloaded = download_authorized_youtube_video(
            youtube_url,
            settings.input_dir,
            authorized=authorized_url_download,
        )
        metadata: dict[str, Any] | None = None
        if settings.youtube_api_key:
            metadata = get_video_information(youtube_url)
        return {
            "source_type": "youtube",
            "video_id": video_id,
            "video_path": str(downloaded.resolve()),
            "title": (metadata or {}).get("title") or f"YouTube {video_id}",
            "metadata": metadata,
        }

    raise ValueError("Provide either local_path or youtube_url.")
