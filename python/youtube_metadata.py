"""YouTube Data API v3 metadata client."""

import os
import re
from typing import Any

import requests

from config.settings import get_settings


def get_video_metadata(video_id: str, *, api_key: str | None = None) -> dict[str, Any]:
    """Retrieve public snippet and duration metadata for a YouTube video ID."""
    settings = get_settings()
    resolved_key = (api_key or os.getenv("YOUTUBE_API_KEY") or settings.youtube_api_key or "").strip()

    if not resolved_key:
        raise ValueError("YouTube API key was not found in .env.")

    url = "https://www.googleapis.com/youtube/v3/videos"
    params = {
        "part": "snippet,contentDetails",
        "id": video_id,
        "key": resolved_key,
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as error:
        raise RuntimeError(f"YouTube API request failed: {error}") from error

    items = data.get("items", [])
    if not items:
        raise ValueError("Video not found or unavailable through the API.")

    video = items[0]
    snippet = video["snippet"]
    details = video["contentDetails"]

    return {
        "video_id": video_id,
        "title": snippet["title"],
        "channel": snippet["channelTitle"],
        "description": snippet.get("description", ""),
        "duration": details["duration"],
        "thumbnail": snippet.get("thumbnails", {}),
    }


def duration_to_seconds(duration: str) -> int:
    """Convert a YouTube ISO 8601 duration string (e.g., PT1H2M30S or P0D) into seconds."""
    if duration == "P0D":
        return 0

    match = re.fullmatch(
        r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?",
        duration,
    )
    if not match or duration in {"P", "PT"}:
        raise ValueError("Invalid YouTube duration format.")

    days, hours, minutes, seconds = (int(value or 0) for value in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds
