
import sys
from pathlib import Path

PYTHON_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PYTHON_FOLDER))

from video_input import get_video_information

VIDEO_URL = "https://www.youtube.com/live/91c96JtcIFg?si=qPdSt401Si7xi1uf"

try:
    video_info = get_video_information(VIDEO_URL)

    print("\n--- VIDEO INPUT TEST ---")
    print("Video ID:", video_info["video_id"])
    print("Title:", video_info["title"])
    print("Channel:", video_info["channel"])
    print("Duration:", video_info["duration_seconds"], "seconds")

except Exception as error:
    print("Error:", error)
