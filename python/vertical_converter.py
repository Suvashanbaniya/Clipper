
import subprocess
import json
from pathlib import Path
from fractions import Fraction


def get_video_fps(input_path):

    # Ask FFprobe to read the video's frame rate
    command = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate,r_frame_rate",
        "-of", "json",
        input_path
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True
        )

        # Convert FFprobe's JSON response into Python data
        video_data = json.loads(result.stdout)

        stream = video_data["streams"][0]

        # Prefer the average frame rate
        fps_value = stream.get("avg_frame_rate", "0/0")

        # Use the real frame rate if the average is unavailable
        if fps_value == "0/0":
            fps_value = stream.get("r_frame_rate", "0/0")

        # Convert a fraction such as 30000/1001 into a number
        return float(Fraction(fps_value))

    except (subprocess.CalledProcessError, KeyError, ValueError, IndexError) as error:
        raise RuntimeError(
            "Could not detect the video's frame rate."
        ) from error


def convert_to_vertical(input_path, output_path):

    # Create the output folder if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Detect the original video's FPS
    original_fps = get_video_fps(input_path)

    print(f"Original FPS: {original_fps:.2f}")

    # Prepare the vertical conversion filters
    video_filters = (
        "scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,setsar=1"
    )

    # Interpolate only when the original FPS is below 60
    if original_fps < 60:

        print("FPS is below 60. Applying frame interpolation...")

        video_filters += (
            ",minterpolate="
            "fps=60:"
            "mi_mode=mci:"
            "mc_mode=aobmc:"
            "me_mode=bidir:"
            "vsbmc=1"
        )

        output_fps = 60

    else:

        print("FPS is already 60 or higher. Keeping original FPS.")

        output_fps = original_fps

    # FFmpeg command for vertical conversion
    command = [
        "ffmpeg",
        "-i", input_path,

        # Apply vertical cropping and optional interpolation
        "-vf", video_filters,

        "-map", "0:v:0",
        "-map", "0:a?",

        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "23",
        "-pix_fmt", "yuv420p",

        # Keep the original audio
        "-c:a", "aac",
        "-b:a", "192k",

        "-movflags", "+faststart",
        "-y",
        output_path
    ]

    try:
        # Execute FFmpeg
        subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True
        )

        return {
            "status": "success",
            "output_path": output_path,
            "original_fps": round(original_fps, 2),
            "output_fps": round(output_fps, 2),
            "interpolation_applied": original_fps < 60,
            "message": "Vertical video created successfully!"
        }

    except subprocess.CalledProcessError as error:

        # Include FFmpeg's error message to help with debugging
        raise RuntimeError(
            f"Vertical video conversion failed: {error.stderr[-2000:]}"
        ) from error
