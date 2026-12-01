
from urllib.parse import urlparse, parse_qs
import re


def extract_video_id(video_url):
    """
    Validate a YouTube URL and extract its 11-character video ID.
    """

    if not isinstance(video_url, str) or not video_url.strip():
        raise ValueError("Please provide a YouTube URL.")

    video_url = video_url.strip()

    # Add HTTPS if the user omitted the protocol.
    if "://" not in video_url:
        video_url = "https://" + video_url

    parsed_url = urlparse(video_url)

    # Only accept genuine YouTube domains.
    allowed_domains = {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be"
    }

    if parsed_url.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    if parsed_url.hostname not in allowed_domains:
        raise ValueError("This is not a supported YouTube URL.")

    video_id = None

    # Handle short URLs: youtu.be/VIDEO_ID
    if parsed_url.hostname == "youtu.be":
        video_id = parsed_url.path.strip("/").split("/")[0]

    # Handle standard watch URLs.
    elif parsed_url.path == "/watch":
        query_parameters = parse_qs(parsed_url.query)
        video_id = query_parameters.get("v", [None])[0]

    # Handle Live, Shorts, and embedded URLs.
    else:
        match = re.match(
            r"^/(?:live|shorts|embed)/([^/]+)",
            parsed_url.path
        )

        if match:
            video_id = match.group(1)

    # YouTube video IDs contain exactly 11 valid characters.
    if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Could not find a valid YouTube video ID.")

    return video_id
