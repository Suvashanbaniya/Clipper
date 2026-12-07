
import json
from pathlib import Path
import requests

from audio_extractor import extract_audio
from transcriber import transcribe_audio
from moment_analyzer import analyze_moments
from clip_extractor import extract_clip
from video_analyzer import inspect_video


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FOLDER = PROJECT_ROOT / "input" / "movies"
TEMP_FOLDER = PROJECT_ROOT / "temp"
CLIP_FOLDER = PROJECT_ROOT / "output" / "clips"


# --------------------------------------------------
# VIDEO INPUT
# --------------------------------------------------

video_path = INPUT_FOLDER / "test_movie.mp4"


# --------------------------------------------------
# N8N WEBHOOK CONNECTION
# --------------------------------------------------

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


# --------------------------------------------------
# MAIN VIDEO PROCESSING PIPELINE
# --------------------------------------------------

try:

    # Create required folders.
    TEMP_FOLDER.mkdir(parents=True, exist_ok=True)
    CLIP_FOLDER.mkdir(parents=True, exist_ok=True)

    # Check whether the input video exists.
    if not video_path.exists():
        raise FileNotFoundError(
            f"Video file not found: {video_path}"
        )

    # --------------------------------------------------
    # 1. INSPECT VIDEO
    # --------------------------------------------------

    video_info = inspect_video(str(video_path))

    video_duration = video_info["duration"]

    print("\n--- VIDEO INFORMATION ---")
    print("Duration:", video_duration, "seconds")
    print("Resolution:", video_info["width"], "x", video_info["height"])

    # --------------------------------------------------
    # 2. EXTRACT AUDIO
    # --------------------------------------------------

    audio_path = TEMP_FOLDER / "extracted_audio.wav"

    audio_result = extract_audio(
        str(video_path),
        str(audio_path)
    )

    print("\n", audio_result["message"])

    # --------------------------------------------------
    # 3. TRANSCRIBE AUDIO USING WHISPER
    # --------------------------------------------------

    segments = transcribe_audio(str(audio_path))

    transcript_path = TEMP_FOLDER / "transcription.json"

    with open(transcript_path, "w", encoding="utf-8") as file:
        json.dump(
            segments,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Transcript saved:", transcript_path)

    # --------------------------------------------------
    # 4. IDENTIFY INTERESTING MOMENTS USING LLAMA 3
    # --------------------------------------------------

    moments = analyze_moments(
        str(transcript_path),
        video_duration
    )

    print("\n--- AI SELECTED MOVIE MOMENTS ---")

    if not moments:
        print("No interesting moments found.")

    # --------------------------------------------------
    # 5. EXTRACT AND UPLOAD HORIZONTAL CLIPS
    # --------------------------------------------------

    for index, moment in enumerate(moments, start=1):

        print(f"\nProcessing Moment {index}")

        print("Category:", moment["category"])
        print("Hook:", moment["hook"])

        print(
            f"Timestamp: {moment['start']:.2f}s - "
            f"{moment['end']:.2f}s"
        )

        # Extract the original horizontal clip.
        output_path = CLIP_FOLDER / f"moment_{index}.mp4"

        result = extract_clip(
            str(video_path),
            moment["start"],
            moment["end"],
            str(output_path)
        )

        print(result["message"])

        # Upload only if extraction succeeded.
        if result.get("status") == "success" and output_path.exists():

            print("Uploading horizontal clip to n8n...")

            upload_result = send_clip_to_n8n(
                str(output_path),
                moment["hook"]
            )

            print("n8n response:", upload_result)

        else:
            print("Clip extraction failed. Skipping upload.")

    print("\nAll clips have been processed!")

# --------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------

except Exception as exc:

    print("\nPipeline Error:", exc)
