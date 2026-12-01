import json
from pathlib import Path

from flask import Flask, jsonify, request

from video_analyzer import inspect_video
from audio_extractor import extract_audio
from transcriber import transcribe_audio
from moment_analyzer import analyze_moments


# Create our Flask application
app = Flask(__name__)

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MOVIES_FOLDER = PROJECT_ROOT / "input" / "movies"
TEMP_FOLDER = PROJECT_ROOT / "temp"


# Check whether the API is running
@app.route("/health", methods=["GET"])
def health_check():

    return jsonify({
        "status": "success",
        "message": "AI Movie Clipper API is running!",
        "service": "Movie Clipper"
    })


# Receive video metadata from n8n
@app.route("/analyze", methods=["POST"])
def analyze_video():

    data = request.get_json(silent=True) or {}

    if not data:
        return jsonify({
            "status": "error",
            "message": "No video data received"
        }), 400

    if not data.get("video_id") or not data.get("title"):
        return jsonify({
            "status": "error",
            "message": "Video ID and title are required"
        }), 400

    return jsonify({
        "status": "success",
        "message": "Video metadata received successfully!",
        "video_id": data["video_id"],
        "title": data["title"],
        "channel": data.get("channel", "Unknown")
    })


# Inspect a video stored in input/movies
@app.route("/inspect", methods=["POST"])
def inspect_movie():

    data = request.get_json(silent=True) or {}
    filename = data.get("filename")

    if not filename:
        return jsonify({
            "status": "error",
            "message": "Filename is required"
        }), 400

    if Path(filename).name != filename:
        return jsonify({
            "status": "error",
            "message": "Send only a filename, not a path"
        }), 400

    video_path = MOVIES_FOLDER / filename

    if not video_path.is_file():
        return jsonify({
            "status": "error",
            "message": "Video file not found in input/movies"
        }), 404

    try:
        video_info = inspect_video(str(video_path))

        return jsonify({
            "status": "success",
            "message": "Video inspected successfully",
            "filename": filename,
            "video_info": video_info
        })

    except (RuntimeError, ValueError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400


# Process an authorized video file
@app.route("/process", methods=["POST"])
def process_video():

    data = request.get_json(silent=True) or {}
    filename = data.get("filename")

    # Validate the filename
    if not filename:
        return jsonify({
            "status": "error",
            "message": "Filename is required"
        }), 400

    # Prevent folder paths
    if Path(filename).name != filename:
        return jsonify({
            "status": "error",
            "message": "Send only a filename"
        }), 400

    video_path = MOVIES_FOLDER / filename

    if not video_path.is_file():
        return jsonify({
            "status": "error",
            "message": "Video file not found"
        }), 404

    try:
        # 1. Inspect the video
        video_info = inspect_video(str(video_path))
        video_duration = float(video_info["duration"])

        TEMP_FOLDER.mkdir(parents=True, exist_ok=True)

        # 2. Extract audio
        audio_path = TEMP_FOLDER / f"{video_path.stem}.wav"

        extract_audio(
            str(video_path),
            str(audio_path)
        )

        # 3. Transcribe audio using Whisper
        segments = transcribe_audio(str(audio_path))

        # 4. Save the transcript
        transcript_path = TEMP_FOLDER / f"{video_path.stem}_transcription.json"

        transcript_path.write_text(
            json.dumps(segments, indent=4, ensure_ascii=False),
            encoding="utf-8"
        )

        # 5. Ask Llama 3 to identify interesting moments
        moments = analyze_moments(
            str(transcript_path),
            video_duration
        )

        # 6. Return the analysis results
        return jsonify({
            "status": "success",
            "message": "Video analysis completed successfully!",
            "filename": filename,
            "video_info": video_info,
            "segments_count": len(segments),
            "moments_count": len(moments),
            "moments": moments,
            "transcript_path": str(transcript_path)
        })

    except (RuntimeError, ValueError, json.JSONDecodeError) as error:
        app.logger.exception("Video processing failed")

        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception:
        app.logger.exception("Unexpected video processing error")

        return jsonify({
            "status": "error",
            "message": "An unexpected error occurred during video processing."
        }), 500


# Start the server
if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5001,
        debug=False
    )