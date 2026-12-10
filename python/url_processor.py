"""YouTube URL validation and download helpers.

Reuses the project's existing URL-processing functionality: validates a
YouTube URL, downloads the video with yt-dlp, and returns local metadata
so the rest of the pipeline (audio -> Whisper -> moment analysis ->
clip extraction -> vertical conversion) can treat it like any local file.
"""

import re
from urllib.parse import urlparse, parse_qs
from pathlib import Path

import yt_dlp

ALLOWED_YOUTUBE_DOMAINS = {
    "youtube.com", "www.youtube.com", "m.youtube.com",
    "youtu.be", "www.youtu.be",
}


def normalize_youtube_url(url):
    """Return the trimmed URL if it is a YouTube URL, else ``None``."""
    url = (url or "").strip()
    if not url:
        return None
    try:
        parsed = urlparse(url)
    except Exception:
        return None
    host = (parsed.netloc or "").lower()
    # Strip any port / userinfo before checking the host.
    host = host.split("@")[-1].split(":")[0]
    if host not in ALLOWED_YOUTUBE_DOMAINS:
        return None
    return url

def extract_video_id(url):
    url = normalize_youtube_url(url)
    if not url:
        return None
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if host in ("youtu.be", "www.youtu.be"):
        vid = parsed.path.strip("/").split("/")[0]
        return vid or None
    if "youtube.com" in host:
        if parsed.path == "/watch":
            qs = parse_qs(parsed.query)
            ids = qs.get("v")
            if ids:
                return ids[0]
        m = re.match(r"^/(?:shorts|embed|v)/([^/?#]+)", parsed.path)
        if m:
            return m.group(1)
    return None

class YoutubeDownloadError(Exception):
    """Raised when yt-dlp fails to download (private, unavailable, etc.)."""
    pass


def download_youtube_video(url, output_dir, max_height=480):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vid = extract_video_id(url)
    if not vid:
        raise ValueError("Invalid YouTube URL.")
    outtmpl = str(output_dir / "%(title).80s [%(id)s].%(ext)s")
    ydl_opts = {
        "format": (
            f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
            "best[ext=mp4]/best"
        ),
        "outtmpl": outtmpl,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as e:
        msg = str(e).lower()
        if "private" in msg:
            hint = "This YouTube video is private."
        elif "unavailable" in msg or "removed" in msg or "been deleted" in msg:
            hint = "This YouTube video is unavailable or has been removed."
        elif "sign in" in msg or "bot" in msg:
            hint = "YouTube blocked the download (bot check). Try again later or use a different video."
        else:
            hint = "Download failed. Check the URL and your connection."
        raise YoutubeDownloadError(hint) from e
    title = info.get("title", vid)
    filename = ydl.prepare_filename(info)
    # ensure mp4
    base = Path(filename)
    if base.suffix.lower() != ".mp4":
        cand = base.with_suffix(".mp4")
        if cand.exists():
            filename = str(cand)
    return {
        "video_id": vid,
        "title": title,
        "file_path": filename,
        "duration": info.get("duration"),
        "uploader": info.get("uploader"),
        "webpage_url": info.get("webpage_url", url),
    }

def sanitize_title(title):
    if not title:
        return "video"
    title = re.sub(r'[\\/:*?"<>|]', "_", title)
    title = re.sub(r"\s+", " ", title).strip()
    return title[:80] or "video"
