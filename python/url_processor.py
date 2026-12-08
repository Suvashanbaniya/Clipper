"""YouTube URL validation and video ID extraction."""

import re
from urllib.parse import parse_qs, urlparse


ALLOWED_YOUTUBE_DOMAINS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
}


def extract_video_id(video_url: str) -> str:
    """Validate a YouTube URL and extract its 11-character video ID."""
    if not isinstance(video_url, str) or not video_url.strip():
        raise ValueError("Please provide a YouTube URL.")

    cleaned_url = video_url.strip()
    if "://" not in cleaned_url:
        cleaned_url = "https://" + cleaned_url

    parsed_url = urlparse(cleaned_url)
    if parsed_url.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    hostname = (parsed_url.hostname or "").lower()
    if hostname not in ALLOWED_YOUTUBE_DOMAINS:
        raise ValueError("This is not a supported YouTube URL.")

    video_id: str | None = None
    path = parsed_url.path.rstrip("/")

    if hostname == "youtu.be":
        video_id = path.lstrip("/").split("/")[0] if path else None
    elif path == "/watch":
        query_parameters = parse_qs(parsed_url.query)
        video_id = query_parameters.get("v", [None])[0]
    else:
        match = re.match(r"^/(?:live|shorts|embed)/([^/]+)", path)
        if match:
            video_id = match.group(1)

    if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Could not find a valid YouTube video ID.")

    return video_id


def normalize_youtube_url(video_url: str) -> str:
    """Return a canonical YouTube watch URL for a validated YouTube link."""
    video_id = extract_video_id(video_url)
    return f"https://www.youtube.com/watch?v={video_id}"
