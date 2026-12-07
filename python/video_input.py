
from url_processor import extract_video_id
from youtube_metadata import get_video_metadata, duration_to_seconds


def get_video_information(video_url):
    """
    Accept a YouTube URL and return validated video information.
    """

    # Step 1: Extract the video ID.
    video_id = extract_video_id(video_url)

    # Step 2: Retrieve metadata using the YouTube API.
    metadata = get_video_metadata(video_id)

    # Step 3: Convert duration into seconds.
    metadata["duration_seconds"] = duration_to_seconds(
        metadata["duration"]
    )

    return metadata
