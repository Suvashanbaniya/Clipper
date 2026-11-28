
import sys
from pathlib import Path

# Locate the project folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Allow Python to import files from the python folder
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from smart_crop import smart_crop_video

# Input and output paths
video_path = PROJECT_ROOT / "input" / "movies" / "test_movie.mp4"

output_path = (
    PROJECT_ROOT / "temp" / "smart_crop_tracking_preview.mp4"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

# Run the actual smart-cropping function
result = smart_crop_video(
    input_path=video_path,
    output_path=output_path
)

print("\nTest completed!")
print("Result:", result)
print("Output:", output_path)
