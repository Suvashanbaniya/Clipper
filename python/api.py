
"""Flask API for AI Movie Clipper with YouTube URL clipping."""

import json
import threading
import uuid
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory, abort

from video_analyzer import inspect_video
from yt_clipper import process_youtube_url, YoutubeClippingError
from url_processor import normalize_youtube_url, extract_video_id

# Resolve project root & static web folder reliably
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = PROJECT_ROOT / "web"
YT_CLIPS_DIR = PROJECT_ROOT / "yt-clips"

# Create our Flask application
app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")

# In-memory job store (simple, no external deps)
JOBS = {}
JOBS_LOCK = threading.Lock()


def _set_job(job_id: str, status: str, **extra):
    with JOBS_LOCK:
        JOBS[job_id] = {"status": status, **extra}


def _get_job(job_id: str):
    with JOBS_LOCK:
        return JOBS.get(job_id)


# ---------- Existing endpoints (unchanged) ----------

@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "success",
        "message": "AI Movie Clipper API is running!",
        "service": "Movie Clipper"
    })


@app.route("/analyze", methods=["POST"])
def analyze_video():
    data = request.get_json()
    if not data:
        return jsonify({"status": "error", "message": "No video data received"}), 400
    if not data.get("video_id") or not data.get("title"):
        return jsonify({"status": "error", "message": "Video ID and title are required"}), 400
    return jsonify({
        "status": "success",
        "message": "Video metadata received successfully!",
        "video_id": data["video_id"],
        "title": data["title"],
        "channel": data.get("channel", "Unknown")
    })


@app.route("/inspect", methods=["POST"])
def inspect_movie():
    data = request.get_json(silent=True) or {}
    filename = data.get("filename")
    if not filename:
        return jsonify({"status": "error", "message": "Filename is required"}), 400
    if Path(filename).name != filename:
        return jsonify({"status": "error", "message": "Send only a filename, not a path"}), 400
    project_root = Path(__file__).resolve().parent.parent
    movies_folder = project_root / "input" / "movies"
    video_path = movies_folder / filename
    if not video_path.is_file():
        return jsonify({"status": "error", "message": "Video file not found in input/movies"}), 404
    try:
        video_info = inspect_video(str(video_path))
        return jsonify({
            "status": "success",
            "message": "Video inspected successfully",
            "filename": filename,
            "video_info": video_info
        })
    except (RuntimeError, ValueError) as error:
        return jsonify({"status": "error", "message": str(error)}), 400


# ---------- New YouTube clipping endpoints ----------

@app.route("/yt-clips/validate", methods=["POST"])
def validate_youtube_url():
    """Validate a YouTube URL without downloading."""
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()
    norm = normalize_youtube_url(url)
    if not norm:
        return jsonify({"status": "error", "message": "Invalid YouTube URL", "valid": False}), 400
    vid = extract_video_id(norm)
    return jsonify({
        "status": "success",
        "message": "Valid YouTube URL",
        "valid": True,
        "video_id": vid,
        "normalized_url": norm
    })


@app.route("/yt-clips/start", methods=["POST"])
def start_yt_clips():
    """Start an async YouTube clipping job."""
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()
    if not url:
        return jsonify({"status": "error", "message": "YouTube URL is required"}), 400

    norm = normalize_youtube_url(url)
    if not norm:
        return jsonify({"status": "error", "message": "Invalid YouTube URL"}), 400

    job_id = str(uuid.uuid4())[:8]
    _set_job(job_id, "queued", url=norm, progress="Queued", clips=[])

    def worker():
        _set_job(job_id, "running", progress="Starting download...")
        try:
            def on_progress(msg):
                _set_job(job_id, "running", progress=msg)
            result = process_youtube_url(norm, progress=on_progress)
            _set_job(job_id, "completed", progress="Done", **result)
        except YoutubeClippingError as e:
            _set_job(job_id, "error", progress=str(e), message=str(e))
        except Exception as e:
            _set_job(job_id, "error", progress=f"Error: {e}", message=str(e))

    threading.Thread(target=worker, daemon=True).start()
    return jsonify({"status": "success", "job_id": job_id})


@app.route("/yt-clips/status/<job_id>", methods=["GET"])
def yt_clips_status(job_id):
    job = _get_job(job_id)
    if not job:
        return jsonify({"status": "error", "message": "Job not found"}), 404
    return jsonify(job)


@app.route("/yt-clips/list", methods=["GET"])
def list_yt_clips():
    """List all generated clip folders under yt-clips/."""
    root = YT_CLIPS_DIR
    if not root.exists():
        return jsonify({"status": "success", "videos": []})
    videos = []
    for folder in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not folder.is_dir():
            continue
        meta_path = folder / "metadata.json"
        clips = []
        if meta_path.exists():
            try:
                clips = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        videos.append({
            "folder": folder.name,
            "clip_count": len(clips),
            "clips": clips,
        })
    return jsonify({"status": "success", "videos": videos})


@app.route("/yt-clips/files/<folder>/<path:filename>", methods=["GET"])
def serve_yt_clip(folder, filename):
    """Serve a generated clip file."""
    # Prevent path traversal: folder/filename must stay inside yt-clips/
    root = (YT_CLIPS_DIR / folder).resolve()
    target = (root / filename).resolve()
    if YT_CLIPS_DIR.resolve() not in target.parents and target != YT_CLIPS_DIR.resolve():
        abort(404)
    return send_from_directory(root, Path(filename).name)


# Serve the web UI at root
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


# Start the server
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
