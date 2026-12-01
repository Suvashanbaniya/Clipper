import sys
from pathlib import Path

# Add the parent python folder to Python's import search path.
PYTHON_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PYTHON_FOLDER))

from url_processor import extract_video_id


VIDEO_URL = "https://www.youtube.com/live/91c96JtcIFg?si=qPdSt401Si7xi1uf"

try:
    video_id = extract_video_id(VIDEO_URL)

    print("YouTube URL is valid!")
    print("Video ID:", video_id)

except ValueError as error:
    print("Error:", error)