
import json
from pathlib import Path
import requests

from audio_extractor import extract_audio
from transcriber import transcribe_audio
from moment_analyzer import analyze_moments
from clip_extractor import extract_clip
from smart_crop import smart_crop_video
from video_analyzer import inspect_video


# Project folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FOLDER = PROJECT_ROOT / "input" / "movies"
TEMP_FOLDER = PROJECT_ROOT / "temp"
CLIP_FOLDER = PROJECT_ROOT / "output" / "clips"
FINAL_FOLDER = PROJECT_ROOT / "output" / "final"

# Current test video (we will make this dynamic next)
video_path = INPUT_FOLDER / "test_movie.mp4"

# Send a completed video to the n8n Webhook
def send_clip_to_n8n(video_path, title):

    webhook_url = "http://localhost:5678/webhook/clip-ready"

    with open(video_path, "rb") as video_file:
        response = requests.post(
            webhook_url,
            files={
                "data": (
                    Path(video_path).name,
                    video_file,
                    "video/mp4"
                )
            },
            data={"title": title},
            timeout=600
        )

    response.raise_for_status()
    return response.text


try:
    # Create required folders
    TEMP_FOLDER.mkdir(parents=True, exist_ok=True)
    CLIP_FOLDER.mkdir(parents=True, exist_ok=True)
    FINAL_FOLDER.mkdir(parents=True, exist_ok=True)

    # Inspect the original video
    video_info = inspect_video(str(video_path))
    video_duration = video_info["duration"]

    print(f"Original video duration: {video_duration:.2f} seconds")

    # Extract audio from the video
    audio_path = TEMP_FOLDER / "extracted_audio.wav"

    audio_result = extract_audio(
        str(video_path),
        str(audio_path)
    )

    print(audio_result["message"])

    # Transcribe audio using Whisper
    segments = transcribe_audio(str(audio_path))

    # Save timestamped transcript as JSON
    transcript_path = TEMP_FOLDER / "transcription.json"

    with open(transcript_path, "w", encoding="utf-8") as file:
        json.dump(segments, file, indent=4, ensure_ascii=False)

    print(f"Transcript saved to: {transcript_path}")

    # Ask Llama 3 to identify interesting moments
    moments = analyze_moments(
        str(transcript_path),
        video_duration
    )

    print("\n--- AI SELECTED MOVIE MOMENTS ---")

    if not moments:
        print("No interesting moments found.")

    # Process every selected moment
    for index, moment in enumerate(moments, start=1):

        print(f"\nProcessing Moment {index}")
        print("Category:", moment["category"])
        print("Hook:", moment["hook"])

        print(
            f"Timestamp: {moment['start']:.2f}s - "
            f"{moment['end']:.2f}s"
        )

        # Extract the selected video moment
        output_path = CLIP_FOLDER / f"moment_{index}.mp4"

        result = extract_clip(
            str(video_path),
            moment["start"],
            moment["end"],
            str(output_path)
        )

        print(result["message"])

        # Create vertical video using person tracking
        vertical_path = FINAL_FOLDER / f"moment_{index}_vertical.mp4"

        vertical_result = smart_crop_video(
            str(output_path),
            str(vertical_path)
        )

        print(vertical_result["message"])

        # Send completed clip to n8n
        if vertical_result.get("status") == "success":

            upload_result = send_clip_to_n8n(
                vertical_result["output_path"],
                moment["hook"]
            )

            print("n8n response:", upload_result)

    print("\nAll clips have been processed!")

except Exception as exc:
    print("Error:", exc)
