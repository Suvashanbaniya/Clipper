"""End-to-end AI Movie Clipper pipeline orchestrator and CLI."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable
import uuid

import requests

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
for _path in (str(_PROJECT_ROOT), str(_THIS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from audio_extractor import extract_audio
from clip_extractor import extract_clip
from config.settings import get_settings
from metadata_generator import generate_clip_metadata
from moment_analyzer import analyze_moments
from ollama_client import unload_ollama_model
from smart_crop import smart_crop_video, unload_yolo_model
from subtitle_generator import burn_subtitles, generate_subtitles_for_clip
from transcriber import transcribe_audio, unload_whisper_model
from utils.gpu import release_gpu_memory
from utils.job_store import JobStore, compute_source_fingerprint
from vertical_converter import convert_to_vertical
from video_analyzer import inspect_video
from video_input import resolve_video_source


def send_clip_to_n8n(
    video_path: str | Path,
    title: str,
    *,
    metadata: dict[str, Any] | None = None,
    webhook_url: str | None = None,
    webhook_secret: str | None = None,
    timeout: int = 300,
    retries: int = 2,
) -> dict[str, Any]:
    """Upload a finished MP4 clip and its metadata to an n8n webhook."""
    settings = get_settings()
    url = webhook_url or settings.n8n_webhook_url
    secret = webhook_secret if webhook_secret is not None else settings.n8n_webhook_secret
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Clip not found for n8n upload: {path}")

    headers: dict[str, str] = {}
    if secret:
        headers["X-Webhook-Secret"] = secret

    form_data: dict[str, str] = {"title": title}
    if metadata is not None:
        form_data["metadata"] = json.dumps(metadata, ensure_ascii=False)

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with path.open("rb") as video_file:
                response = requests.post(
                    url,
                    files={"data": (path.name, video_file, "video/mp4")},
                    data=form_data,
                    headers=headers,
                    timeout=timeout,
                )
            response.raise_for_status()
            return {
                "status": "sent",
                "status_code": response.status_code,
                "response_text": response.text,
            }
        except requests.RequestException as error:
            last_error = error
            if attempt < retries:
                time.sleep(2 * (attempt + 1))

    raise RuntimeError(f"n8n webhook upload failed ({url}): {last_error}") from last_error


def _report_progress(
    callback: Callable[[str, int], None] | None,
    job_store: JobStore | None,
    job_id: str | None,
    stage: str,
    progress: int,
) -> None:
    if callback:
        callback(stage, progress)
    if job_store and job_id:
        job_store.update_job(job_id, status="running", stage=stage, progress=progress)


def run_pipeline(
    *,
    local_path: str | Path | None = None,
    youtube_url: str | None = None,
    authorized_url_download: bool = False,
    min_duration: float | None = None,
    max_duration: float | None = None,
    max_clips: int | None = None,
    use_smart_crop: bool = True,
    burn_subs: bool = True,
    use_llm_metadata: bool = True,
    notify_n8n: bool = False,
    webhook_url: str | None = None,
    cleanup_temp: bool = True,
    force: bool = False,
    progress_callback: Callable[[str, int], None] | None = None,
    job_store: JobStore | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Execute the complete AI Movie Clipper pipeline from input to finished vertical shorts."""
    settings = get_settings()
    settings.ensure_directories()

    source_type = "youtube" if youtube_url else "local"
    source_value = str(youtube_url or local_path or "").strip()
    if not source_value:
        raise ValueError("Provide either local_path or youtube_url.")

    active_store = job_store or JobStore(settings.db_path)
    fingerprint = compute_source_fingerprint(source_type, source_value)

    if not force:
        existing = active_store.find_completed_by_fingerprint(fingerprint)
        if existing and existing.get("result"):
            # Ensure output files referenced in cached job still exist on disk
            cached_clips = existing["result"].get("clips", [])
            if cached_clips and all(Path(c["final_video_path"]).is_file() for c in cached_clips):
                cached = dict(existing["result"])
                cached["duplicate_skipped"] = True
                cached["cached_job_id"] = existing["job_id"]
                return cached

    active_job_id = job_id or uuid.uuid4().hex[:12]
    if active_store.get_job(active_job_id) is None:
        active_store.create_job(active_job_id, fingerprint, source_type, source_value)

    temp_artifacts: list[Path] = []

    try:
        _report_progress(progress_callback, active_store, active_job_id, "resolving_input", 5)
        source_info = resolve_video_source(
            local_path=local_path,
            youtube_url=youtube_url,
            authorized_url_download=authorized_url_download,
        )
        video_path = Path(source_info["video_path"])
        source_title = source_info.get("title") or video_path.stem
        prefix = f"{video_path.stem}_{active_job_id[:6]}"

        _report_progress(progress_callback, active_store, active_job_id, "inspecting_video", 12)
        video_info = inspect_video(str(video_path))
        video_duration = float(video_info["duration"])
        print(
            f"\n--- VIDEO INFORMATION ---\n"
            f"Source: {video_path.name} | Duration: {video_duration:.2f}s | "
            f"Resolution: {video_info['width']}x{video_info['height']} | FPS: {video_info['fps']}"
        )

        _report_progress(progress_callback, active_store, active_job_id, "extracting_audio", 20)
        audio_path = settings.temp_dir / f"{prefix}.wav"
        temp_artifacts.append(audio_path)
        extract_audio(str(video_path), str(audio_path))

        _report_progress(progress_callback, active_store, active_job_id, "transcribing_audio", 35)
        segments = transcribe_audio(str(audio_path), unload_after=True)
        transcript_path = settings.temp_dir / f"{prefix}_transcription.json"
        transcript_path.write_text(
            json.dumps(segments, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        _report_progress(progress_callback, active_store, active_job_id, "detecting_scenes", 52)
        moments = analyze_moments(
            str(transcript_path),
            video_duration,
            min_duration=min_duration,
            max_duration=max_duration,
            max_clips=max_clips,
        )
        unload_ollama_model()
        release_gpu_memory()
        print(f"\n--- AI SELECTED & RANKED MOMENTS ({len(moments)}) ---", flush=True)

        clips_output: list[dict[str, Any]] = []
        total_moments = max(1, len(moments))

        for index, moment in enumerate(moments, start=1):
            base_progress = 55 + int(((index - 1) / total_moments) * 35)
            _report_progress(
                progress_callback,
                active_store,
                active_job_id,
                f"processing_clip_{index}_of_{total_moments}",
                base_progress,
            )

            print(
                f"\nProcessing Clip {index}/{len(moments)}: "
                f"[{moment['category']}] {moment['suggested_title']} "
                f"({moment['start']:.2f}s - {moment['end']:.2f}s, score={moment['quality_score']})"
            )

            raw_clip_path = settings.clips_dir / f"{prefix}_moment_{index}.mp4"
            extract_clip(
                str(video_path),
                moment["start"],
                moment["end"],
                str(raw_clip_path),
            )

            vertical_raw_path = settings.temp_dir / f"{prefix}_vertical_raw_{index}.mp4"
            temp_artifacts.append(vertical_raw_path)

            if use_smart_crop:
                try:
                    crop_result = smart_crop_video(
                        raw_clip_path,
                        vertical_raw_path,
                        model_path=settings.yolo_model_path,
                        unload_after=(index == len(moments)),
                        preset="veryfast" if burn_subs else "fast",
                    )
                except Exception as crop_error:
                    print(f"Smart crop fallback to FFmpeg center crop: {crop_error}")
                    crop_result = convert_to_vertical(str(raw_clip_path), str(vertical_raw_path))
            else:
                crop_result = convert_to_vertical(str(raw_clip_path), str(vertical_raw_path))

            sub_stem = settings.subtitles_dir / f"{prefix}_short_{index}"
            sub_info = generate_subtitles_for_clip(
                segments,
                moment["start"],
                moment["end"],
                sub_stem,
            )

            final_clip_path = settings.final_dir / f"{prefix}_short_{index}.mp4"
            if burn_subs and sub_info["cues_count"] > 0:
                burn_subtitles(vertical_raw_path, sub_info["ass_path"], final_clip_path)
            else:
                final_clip_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(vertical_raw_path, final_clip_path)

            final_video_info = inspect_video(str(final_clip_path))

            clip_metadata = generate_clip_metadata(
                moment,
                source_title=source_title,
                use_llm=use_llm_metadata,
            )
            metadata_path = settings.metadata_dir / f"{prefix}_short_{index}_metadata.json"
            metadata_path.write_text(
                json.dumps(clip_metadata, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            n8n_result = None
            if notify_n8n:
                n8n_result = send_clip_to_n8n(
                    final_clip_path,
                    clip_metadata["title"],
                    metadata=clip_metadata,
                    webhook_url=webhook_url,
                )

            clips_output.append(
                {
                    "rank": moment.get("rank", index),
                    "start": moment["start"],
                    "end": moment["end"],
                    "duration": final_video_info["duration"],
                    "category": moment["category"],
                    "quality_score": moment["quality_score"],
                    "scores": moment.get("scores", {}),
                    "reason": moment["reason"],
                    "dialogue_summary": moment.get("dialogue_summary", ""),
                    "raw_clip_path": str(raw_clip_path),
                    "final_video_path": str(final_clip_path),
                    "srt_path": sub_info["srt_path"],
                    "ass_path": sub_info["ass_path"],
                    "subtitles_burned": bool(burn_subs and sub_info["cues_count"] > 0),
                    "subtitle_cues_count": sub_info["cues_count"],
                    "metadata_path": str(metadata_path),
                    "metadata": clip_metadata,
                    "video_info": final_video_info,
                    "crop_info": crop_result,
                    "n8n_result": n8n_result,
                }
            )

        _report_progress(progress_callback, active_store, active_job_id, "finalizing", 95)

        if cleanup_temp:
            for artifact in temp_artifacts:
                if artifact.is_file():
                    artifact.unlink(missing_ok=True)

        if use_llm_metadata:
            unload_ollama_model()
        release_gpu_memory()

        result_payload = {
            "status": "success",
            "job_id": active_job_id,
            "source_type": source_type,
            "source_title": source_title,
            "video_path": str(video_path),
            "video_info": video_info,
            "transcript_path": str(transcript_path),
            "segments_count": len(segments),
            "clips_count": len(clips_output),
            "clips": clips_output,
            "duplicate_skipped": False,
        }

        active_store.update_job(
            active_job_id,
            status="completed",
            stage="completed",
            progress=100,
            result=result_payload,
        )
        return result_payload

    except Exception as exc:
        unload_whisper_model()
        unload_yolo_model()
        release_gpu_memory()
        active_store.update_job(
            active_job_id,
            status="failed",
            stage="failed",
            error_message=str(exc),
        )
        raise


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Movie Clipper CLI Pipeline")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--video",
        default=None,
        help="Path or filename of local video (defaults to input/movies/test_movie.mp4)",
    )
    source_group.add_argument(
        "--url",
        default=None,
        help="Authorized YouTube video URL",
    )
    parser.add_argument(
        "--authorized-url-download",
        action="store_true",
        help="Confirm explicit authorization to download the provided YouTube URL",
    )
    parser.add_argument("--min-duration", type=float, default=None)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--no-smart-crop", action="store_true")
    parser.add_argument("--no-subtitles", action="store_true")
    parser.add_argument("--no-llm-metadata", action="store_true")
    parser.add_argument("--notify-n8n", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    settings = get_settings()
    local_target = None if args.url else (args.video or str(settings.input_dir / "test_movie.mp4"))

    result = run_pipeline(
        local_path=local_target,
        youtube_url=args.url,
        authorized_url_download=args.authorized_url_download,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        max_clips=args.max_clips,
        use_smart_crop=not args.no_smart_crop,
        burn_subs=not args.no_subtitles,
        use_llm_metadata=not args.no_llm_metadata,
        notify_n8n=args.notify_n8n,
        cleanup_temp=not args.keep_temp,
        force=args.force,
    )
    print(f"\nPipeline complete! Generated {result['clips_count']} vertical clip(s).")
    for clip in result["clips"]:
        print(
            f"  Rank {clip['rank']}: {clip['metadata']['title']} -> {clip['final_video_path']} "
            f"({clip['duration']:.2f}s, {clip['video_info']['width']}x{clip['video_info']['height']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
