
import sys
from pathlib import Path

# Find the Python project folder.
PYTHON_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PYTHON_FOLDER))

from youtube_metadata import (
    get_video_metadata,
    duration_to_seconds
)

VIDEO_ID = "91c96JtcIFg"

try:
    # Retrieve YouTube video information.
    metadata = get_video_metadata(VIDEO_ID)

    # Convert the duration into seconds.
    duration_seconds = duration_to_seconds(
        metadata["duration"]
    )

    print("\n--- YOUTUBE VIDEO INFORMATION ---")
    print("Title:", metadata["title"])
    print("Channel:", metadata["channel"])
    print("Original duration:", metadata["duration"])
    print("Duration in seconds:", duration_seconds)

except Exception as error:
    print("Error:", error)
