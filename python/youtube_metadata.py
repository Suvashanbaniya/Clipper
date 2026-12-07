
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


# Find the project root and load its .env file.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def get_video_metadata(video_id):

    # Read the API key securely from the environment.
    api_key = os.getenv("YOUTUBE_API_KEY")

    if not api_key:
        raise ValueError("YouTube API key was not found in .env.")

    # YouTube Data API endpoint.
    url = "https://www.googleapis.com/youtube/v3/videos"

    # Parameters sent to YouTube.
    params = {
        "part": "snippet,contentDetails",
        "id": video_id,
        "key": api_key
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()
        data = response.json()

        # Check whether YouTube returned a matching video.
        items = data.get("items", [])

        if not items:
            raise ValueError(
                "Video not found or unavailable through the API."
            )

        video = items[0]
        snippet = video["snippet"]
        details = video["contentDetails"]

        # Return only the information our project needs.
        return {
            "video_id": video_id,
            "title": snippet["title"],
            "channel": snippet["channelTitle"],
            "description": snippet["description"],
            "duration": details["duration"],
            "thumbnail": snippet.get("thumbnails", {})
        }

    except requests.RequestException as error:
        raise RuntimeError(
            f"YouTube API request failed: {error}"
        ) from error



def duration_to_seconds(duration):
    """Convert YouTube ISO 8601 duration into seconds."""
    import re

    match = re.fullmatch(
        r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?",
        duration
    )

    if not match:
        raise ValueError("Invalid YouTube duration format.")

    hours, minutes, seconds = (
        int(value or 0) for value in match.groups()
    )

    return hours * 3600 + minutes * 60 + seconds
