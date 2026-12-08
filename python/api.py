"""Flask REST API server for n8n orchestration and local AI Movie Clipper execution."""

import json
from pathlib import Path
import shutil
import sys
import threading
import uuid
from typing import Any

from flask import Flask, jsonify, request
import requests

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
for _path in (str(_PROJECT_ROOT), str(_THIS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from config.settings import get_settings
from main import run_pipeline
from ollama_client import check_ollama_health
from social_publisher import SocialPublisher, get_platform_requirements
from utils.gpu import get_device_info
from utils.job_store import JobStore, compute_source_fingerprint
from video_analyzer import inspect_video
from video_input import get_video_information

app = Flask(__name__)


def _get_job_store() -> JobStore:
    return JobStore(get_settings().db_path)


def _validate_webhook_secret() -> tuple[bool, Any]:
    expected = get_settings().n8n_webhook_secret
    if not expected:
        return True, None
    provided = request.headers.get("X-Webhook-Secret", "")
    if provided != expected:
        return False, (jsonify({"status": "error", "message": "Invalid webhook secret"}), 401)
    return True, None


def _resolve_safe_local_filename(filename: str) -> Path:
    if Path(filename).name != filename:
        raise ValueError("Send only a filename, not a directory path.")
    candidate = get_settings().input_dir / filename
    if not candidate.is_file():
        raise FileNotFoundError(f"Video file not found in input/movies: {filename}")
    return candidate


def _post_callback(callback_url: str, payload: dict[str, Any]) -> None:
    if not callback_url:
        return
    headers = {"Content-Type": "application/json"}
    secret = get_settings().n8n_webhook_secret
    if secret:
        headers["X-Webhook-Secret"] = secret
    try:
        requests.post(callback_url, json=payload, headers=headers, timeout=30)
    except requests.RequestException as error:
        app.logger.warning("Failed to send callback to %s: %s", callback_url, error)


@app.route("/health", methods=["GET"])
def health_check():
    """Return service health, GPU/CUDA status, FFmpeg presence, and Ollama status."""
    ollama = check_ollama_health()
    return jsonify(
        {
            "status": "success",
            "message": "AI Movie Clipper API is running!",
            "service": "Movie Clipper",
            "gpu": get_device_info(),
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
            "ffprobe_available": shutil.which("ffprobe") is not None,
            "ollama": ollama,
        }
    )


@app.route("/analyze", methods=["POST"])
def analyze_video():
    """Validate and echo incoming video metadata from n8n."""
    ok, err = _validate_webhook_secret()
    if not ok:
        return err

    data = request.get_json(silent=True) or {}
    if not data:
        return jsonify({"status": "error", "message": "No video data received"}), 400

    if not data.get("video_id") or not data.get("title"):
        return jsonify({"status": "error", "message": "Video ID and title are required"}), 400

    return jsonify(
        {
            "status": "success",
            "message": "Video metadata received successfully!",
            "video_id": data["video_id"],
            "title": data["title"],
            "channel": data.get("channel", "Unknown"),
        }
    )


@app.route("/inspect", methods=["POST"])
def inspect_movie():
    """Inspect a local movie in input/movies or retrieve metadata for a YouTube URL."""
    ok, err = _validate_webhook_secret()
    if not ok:
        return err

    data = request.get_json(silent=True) or {}
    filename = data.get("filename")
    youtube_url = data.get("youtube_url")

    if not filename and not youtube_url:
        return jsonify({"status": "error", "message": "Provide filename or youtube_url"}), 400

    try:
        if youtube_url:
            yt_info = get_video_information(youtube_url)
            return jsonify(
                {
                    "status": "success",
                    "source_type": "youtube",
                    "youtube_info": yt_info,
                }
            )

        video_path = _resolve_safe_local_filename(str(filename))
        video_info = inspect_video(str(video_path))
        return jsonify(
            {
                "status": "success",
                "message": "Video inspected successfully",
                "source_type": "local",
                "filename": filename,
                "video_info": video_info,
            }
        )
    except FileNotFoundError as error:
        return jsonify({"status": "error", "message": str(error)}), 404
    except (RuntimeError, ValueError) as error:
        return jsonify({"status": "error", "message": str(error)}), 400


@app.route("/process", methods=["POST"])
def process_video():
    """
    Run the full clipping pipeline synchronously or asynchronously.

    Supports local files (`filename`) or authorized YouTube URLs (`youtube_url`).
    Prevents duplicate processing unless `force=true`.
    """
    ok, err = _validate_webhook_secret()
    if not ok:
        return err

    data = request.get_json(silent=True) or {}
    filename = data.get("filename")
    youtube_url = data.get("youtube_url")

    if not filename and not youtube_url:
        return jsonify({"status": "error", "message": "Provide filename or youtube_url"}), 400

    try:
        local_path = _resolve_safe_local_filename(str(filename)) if filename else None
    except FileNotFoundError as error:
        return jsonify({"status": "error", "message": str(error)}), 404
    except ValueError as error:
        return jsonify({"status": "error", "message": str(error)}), 400

    run_async = bool(data.get("async", False))
    force = bool(data.get("force", False))
    authorized_download = bool(data.get("authorized_download", False))
    callback_url = str(data.get("callback_url") or "").strip()

    pipeline_kwargs = {
        "local_path": str(local_path) if local_path else None,
        "youtube_url": str(youtube_url) if youtube_url else None,
        "authorized_url_download": authorized_download,
        "min_duration": data.get("min_duration"),
        "max_duration": data.get("max_duration"),
        "max_clips": data.get("max_clips"),
        "use_smart_crop": bool(data.get("use_smart_crop", True)),
        "burn_subs": bool(data.get("burn_subtitles", True)),
        "use_llm_metadata": bool(data.get("use_llm_metadata", True)),
        "notify_n8n": bool(data.get("notify_n8n", False)),
        "webhook_url": data.get("webhook_url"),
        "cleanup_temp": bool(data.get("cleanup_temp", True)),
        "force": force,
    }

    store = _get_job_store()
    source_type = "youtube" if youtube_url else "local"
    source_value = str(youtube_url or local_path)
    fingerprint = compute_source_fingerprint(source_type, source_value)

    if not force:
        active = store.find_active_by_fingerprint(fingerprint)
        if active:
            return jsonify(
                {
                    "status": "in_progress",
                    "message": "Video is already being processed.",
                    "job_id": active["job_id"],
                    "stage": active["stage"],
                    "progress": active["progress"],
                }
            ), 202

    if run_async:
        job_id = uuid.uuid4().hex[:12]
        store.create_job(job_id, fingerprint, source_type, source_value)

        def _worker():
            try:
                result = run_pipeline(job_store=store, job_id=job_id, **pipeline_kwargs)
                if callback_url:
                    _post_callback(callback_url, {"status": "completed", "job_id": job_id, "result": result})
            except Exception as error:
                app.logger.exception("Async job %s failed", job_id)
                if callback_url:
                    _post_callback(callback_url, {"status": "failed", "job_id": job_id, "error": str(error)})

        threading.Thread(target=_worker, daemon=True).start()
        return jsonify(
            {
                "status": "accepted",
                "message": "Video processing started in background.",
                "job_id": job_id,
                "status_url": f"/jobs/{job_id}",
            }
        ), 202

    try:
        result = run_pipeline(job_store=store, **pipeline_kwargs)
        if callback_url:
            _post_callback(callback_url, {"status": "completed", "job_id": result["job_id"], "result": result})
        return jsonify(result)
    except PermissionError as error:
        return jsonify({"status": "error", "message": str(error)}), 403
    except (RuntimeError, ValueError, FileNotFoundError, json.JSONDecodeError) as error:
        app.logger.exception("Video processing failed")
        return jsonify({"status": "error", "message": str(error)}), 400
    except Exception:
        app.logger.exception("Unexpected video processing error")
        return jsonify(
            {
                "status": "error",
                "message": "An unexpected error occurred during video processing.",
            }
        ), 500


@app.route("/jobs", methods=["GET"])
def list_jobs():
    """List recent processing jobs."""
    limit = min(100, max(1, int(request.args.get("limit", 20))))
    jobs = _get_job_store().list_jobs(limit=limit)
    return jsonify({"status": "success", "jobs": jobs})


@app.route("/jobs/<job_id>", methods=["GET"])
def get_job_status(job_id: str):
    """Return status, progress, and results for a specific processing job."""
    job = _get_job_store().get_job(job_id)
    if not job:
        return jsonify({"status": "error", "message": f"Job not found: {job_id}"}), 404
    return jsonify({"status": "success", "job": job})


@app.route("/publish/requirements", methods=["GET"])
def publishing_requirements():
    """Document official social media API requirements."""
    return jsonify({"status": "success", "platforms": get_platform_requirements()})


@app.route("/publish", methods=["POST"])
def publish_clip():
    """
    Publish or dry-run a finished vertical clip to an authorized social platform.

    Defaults to dry_run=true and requires explicit authorization for real uploads.
    """
    ok, err = _validate_webhook_secret()
    if not ok:
        return err

    data = request.get_json(silent=True) or {}
    clip_path = data.get("clip_path")
    platform = data.get("platform")
    if not clip_path or not platform:
        return jsonify({"status": "error", "message": "clip_path and platform are required"}), 400

    # Restrict clip_path inside project output/ directory to prevent arbitrary file access
    resolved_clip = Path(str(clip_path)).resolve()
    output_root = get_settings().output_dir.resolve()
    try:
        resolved_clip.relative_to(output_root)
    except ValueError:
        return jsonify(
            {"status": "error", "message": "clip_path must reside within the project output/ folder"}
        ), 400

    metadata = data.get("metadata") or {}
    if not metadata and data.get("metadata_path"):
        meta_path = Path(str(data["metadata_path"])).resolve()
        try:
            meta_path.relative_to(output_root)
        except ValueError:
            return jsonify({"status": "error", "message": "Invalid metadata_path"}), 400
        if meta_path.is_file():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    publisher = SocialPublisher(job_store=_get_job_store())
    try:
        result = publisher.publish(
            clip_path=resolved_clip,
            platform=str(platform),
            metadata=metadata,
            authorized=bool(data.get("authorized", False)),
            dry_run=bool(data.get("dry_run", True)),
            scheduled_publish_time=data.get("scheduled_publish_time"),
            public_video_url=data.get("public_video_url"),
            access_token=data.get("access_token"),
            job_id=data.get("job_id"),
        )
        status_code = 403 if result.get("status") == "blocked_unauthorized" else 200
        return jsonify(result), status_code
    except FileNotFoundError as error:
        return jsonify({"status": "error", "message": str(error)}), 404
    except PermissionError as error:
        return jsonify({"status": "error", "message": str(error)}), 403
    except (ValueError, RuntimeError) as error:
        return jsonify({"status": "error", "message": str(error)}), 400


if __name__ == "__main__":
    settings = get_settings()
    app.run(
        host=settings.api_host,
        port=settings.api_port,
        debug=False,
    )
