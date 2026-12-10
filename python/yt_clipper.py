"""High-level orchestration for YouTube URL -> short clips pipeline.

Public function: process_youtube_url(url, progress=None)
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Callable, Optional, Dict, Any, List

from url_processor import download_youtube_video, sanitize_title, normalize_youtube_url, extract_video_id, YoutubeDownloadError
from audio_extractor import extract_audio
from transcriber import transcribe_audio
from moment_analyzer import analyze_moments
from clip_extractor import extract_clip
from vertical_converter import convert_to_vertical
from video_analyzer import inspect_video


MIN_CLIP_SECONDS = 21
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = PROJECT_ROOT / "yt-clips"
TEMP_DIR = PROJECT_ROOT / "temp"


class YoutubeClippingError(Exception):
    """Raised when the YouTube clipping pipeline fails in a user-visible way."""
    pass


def _expand_moment(segments, moment, video_duration):
    """Ensure the moment is at least MIN_CLIP_SECONDS by expanding boundaries."""
    start = moment["start"]
    end = moment["end"]
    duration = end - start
    if duration >= MIN_CLIP_SECONDS:
        return start, end
    needed = MIN_CLIP_SECONDS - duration
    left = needed / 2.0
    right = needed / 2.0
    new_start = max(0.0, start - left)
    new_end = min(video_duration, end + right)
    if new_end - new_start < MIN_CLIP_SECONDS:
        if new_start == 0.0:
            new_end = min(video_duration, new_start + MIN_CLIP_SECONDS)
        elif new_end == video_duration:
            new_start = max(0.0, new_end - MIN_CLIP_SECONDS)
    if new_end - new_start < MIN_CLIP_SECONDS:
        return None
    return new_start, new_end


def _append_metadata(out_dir: Path, clips: List[Dict]):
    metadata_path = out_dir / "metadata.json"
    existing = []
    if metadata_path.exists():
        try:
            existing = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                existing = [existing]
        except Exception:
            existing = []
    existing.extend(clips)
    metadata_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def process_youtube_url(url: str, progress: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Download, transcribe, analyze, and clip a YouTube video.

    Args:
        url: A YouTube URL (watch, shorts, youtu.be, embed, etc.).
        progress: Optional callback(message) for UI/log updates.

    Returns:
        Dict with status, video metadata, output_dir, and clips list.
        Raises YoutubeClippingError on validation/processing failures.
    """
    def log(msg: str):
        if progress:
            progress(msg)
        print(msg)

    # 1) Validate URL
    norm_url = normalize_youtube_url(url)
    if not norm_url:
        raise YoutubeClippingError("Invalid YouTube URL. Paste a watch, shorts, youtu.be, or embed link.")
    vid = extract_video_id(norm_url)
    if not vid:
        raise YoutubeClippingError("Could not extract video ID from URL.")

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Downloading video {vid} ...")
    try:
        info = download_youtube_video(norm_url, str(TEMP_DIR))
    except YoutubeDownloadError:
        raise
    except Exception as e:
        raise YoutubeClippingError(f"Download failed: {e}") from e
    video_path = info["file_path"]
    title = info["title"]
    video_info = inspect_video(video_path)
    video_duration = video_info["duration"]
    log(f"Video duration: {video_duration:.1f}s")

    folder_name = sanitize_title(title)
    out_dir = OUTPUT_ROOT / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2) Audio -> Whisper transcript
    audio_path = str(TEMP_DIR / f"{vid}_audio.wav")
    log("Extracting audio ...")
    extract_audio(video_path, audio_path)
    log("Transcribing with Whisper ...")
    segments = transcribe_audio(audio_path)
    transcript_path = str(TEMP_DIR / f"{vid}_transcript.json")
    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(segments, f, indent=2)
    log(f"Transcript: {len(segments)} segments")

    # 3) AI moment analysis
    log("Analyzing moments with AI ...")
    moments = analyze_moments(transcript_path)
    log(f"AI selected {len(moments)} moments")

    # 4) Extract & verify clips (>= 21s)
    clips = []
    idx = 1
    for m in moments:
        expanded = _expand_moment(segments, m, video_duration)
        if expanded is None:
            log(f"Skipping moment (cannot reach {MIN_CLIP_SECONDS}s): {m.get('hook')}")
            continue
        start, end = expanded
        if end - start < MIN_CLIP_SECONDS:
            continue
        clip_name = f"clip_{idx:03d}.mp4"
        clip_path = out_dir / clip_name
        log(f"Extracting clip {idx}: {start:.1f}s–{end:.1f}s")
        extract_clip(video_path, start, end, str(clip_path))
        vi = inspect_video(str(clip_path))
        if vi["duration"] < MIN_CLIP_SECONDS:
            log(f"Clip too short after export ({vi['duration']:.1f}s), skipping")
            try:
                clip_path.unlink()
            except Exception:
                pass
            continue
        # 5) Vertical conversion (optional, best-effort)
        vert_path = out_dir / f"clip_{idx:03d}_vertical.mp4"
        try:
            convert_to_vertical(str(clip_path), str(vert_path))
        except Exception as e:
            log(f"Vertical conversion failed for clip {idx}: {e}")

        meta = {
            "original_url": norm_url,
            "video_title": title,
            "clip_filename": clip_name,
            "start_time": round(start, 2),
            "end_time": round(end, 2),
            "duration": round(vi["duration"], 2),
            "scene_description": m.get("reason"),
            "hook": m.get("hook"),
            "category": m.get("category"),
            "processed_at": datetime.utcnow().isoformat() + "Z",
        }
        clips.append(meta)
        idx += 1

    _append_metadata(out_dir, clips)
    log(f"Done. {len(clips)} clips saved to {out_dir}")

    return {
        "status": "success",
        "video_title": title,
        "video_id": vid,
        "output_dir": str(out_dir),
        "clips": clips,
    }
