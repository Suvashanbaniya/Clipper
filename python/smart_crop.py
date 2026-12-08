"""Adaptive 9:16 smart cropping combining YOLO11 person tracking and OpenCV face detection."""

from pathlib import Path
import subprocess
import tempfile
from typing import Any

import cv2
import torch
from ultralytics import YOLO

from config.settings import get_settings
from face_detector import detect_faces, detect_faces_in_region
from utils.gpu import release_gpu_memory

_YOLO_CACHE: dict[str, YOLO] = {}


def _get_yolo_model(model_path: Path) -> YOLO:
    key = str(model_path.resolve())
    if key not in _YOLO_CACHE:
        print("\nLoading YOLO model...")
        _YOLO_CACHE[key] = YOLO(key)
    return _YOLO_CACHE[key]


def unload_yolo_model() -> None:
    """Release cached YOLO models and reclaim CUDA VRAM."""
    if _YOLO_CACHE:
        _YOLO_CACHE.clear()
        release_gpu_memory()


def _resolve_model_path(model_path: str | Path) -> Path:
    candidate = Path(model_path)
    if not candidate.is_absolute():
        project_root = Path(__file__).resolve().parent.parent
        candidate = project_root / candidate
    if not candidate.is_file():
        raise FileNotFoundError(f"YOLO model not found: {candidate}")
    return candidate


def _pick_primary_face(faces: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int] | None:
    if not faces:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def smart_crop_video(
    input_path: str | Path,
    output_path: str | Path,
    model_path: str | Path = "yolo11n.pt",
    confidence: float | None = None,
    padding: float | None = None,
    smoothing_factor: float | None = None,
    switch_threshold: float | None = None,
    output_width: int | None = None,
    output_height: int | None = None,
    progress_interval: int = 100,
    unload_after: bool = False,
    preset: str = "fast",
    face_check_interval: int = 4,
) -> dict[str, Any]:
    """
    Detect people and faces, track the dominant speaker/subject, and render a smooth 9:16 video.

    Detection overlays are never drawn on the final video.
    """
    settings = get_settings()
    src = Path(input_path)
    dst = Path(output_path)

    conf = float(confidence if confidence is not None else settings.yolo_confidence)
    pad = float(padding if padding is not None else settings.crop_padding)
    smooth = float(smoothing_factor if smoothing_factor is not None else settings.smoothing_factor)
    switch_ratio = float(switch_threshold if switch_threshold is not None else settings.switch_threshold)
    out_w = int(output_width if output_width is not None else settings.output_width)
    out_h = int(output_height if output_height is not None else settings.output_height)

    if not src.is_file():
        raise FileNotFoundError(f"Input video not found: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)

    if abs(out_w / out_h - 9 / 16) > 0.001:
        raise ValueError("Output dimensions must have a 9:16 aspect ratio.")

    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    print(
        "Using device:",
        torch.cuda.get_device_name(0) if device == 0 else "CPU",
    )

    resolved_model = _resolve_model_path(model_path)
    model = _get_yolo_model(resolved_model)

    video = cv2.VideoCapture(str(src))
    if not video.isOpened():
        raise RuntimeError(f"Could not open the input video: {src}")

    ffmpeg_process: subprocess.Popen | None = None
    stderr_file = tempfile.NamedTemporaryFile(
        mode="w+b",
        suffix=".ffmpeg.log",
        delete=False,
    )
    stderr_log_path = Path(stderr_file.name)

    frame_number = 0
    track_stats: dict[int, dict[str, int]] = {}
    selected_track_id: int | None = None
    faces_detected_frames = 0
    fallback_center_frames = 0

    try:
        frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        original_fps = float(video.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_width <= 0 or frame_height <= 0:
            raise RuntimeError("Invalid input video dimensions.")
        if original_fps <= 0:
            original_fps = float(settings.output_fps)

        aspect_ratio = out_w / out_h
        max_crop_height = min(frame_height, int(frame_width / aspect_ratio))
        max_crop_width = int(max_crop_height * aspect_ratio)
        min_crop_height = min(
            max_crop_height,
            max(240, int(max_crop_height * 0.55)),
        )

        print("\nInput video information:")
        print("Width:", frame_width, "Height:", frame_height, "FPS:", round(original_fps, 2))
        print("Maximum 9:16 crop:", max_crop_width, "x", max_crop_height)

        ffmpeg_command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{original_fps:.6f}",
            "-i",
            "-",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(settings.video_crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(dst),
        ]

        ffmpeg_process = subprocess.Popen(
            ffmpeg_command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
        )

        selected_missing_frames = 0
        MAX_MISSING_FRAMES = 15
        PERSISTENCE_FRAMES = 60

        smoothed_center_x = frame_width / 2.0
        smoothed_center_y = frame_height / 2.0
        smoothed_crop_height = float(max_crop_height)
        cached_face_rel: tuple[float, float, float, float] | None = None
        cached_face_track_id: int | None = None

        # Reset tracker state per video so previous video IDs do not leak
        if hasattr(model, "predictor") and model.predictor is not None:
            model.predictor = None

        print("\nStarting adaptive face + person tracking...", flush=True)

        while True:
            success, frame = video.read()
            if not success:
                break

            frame_number += 1

            results = model.track(
                source=frame,
                persist=True,
                classes=[0],
                conf=conf,
                tracker="bytetrack.yaml",
                device=device,
                verbose=False,
            )
            result = results[0]

            people: list[dict[str, Any]] = []
            if result.boxes is not None:
                has_ids = result.boxes.id is not None
                for idx, box in enumerate(result.boxes):
                    track_id = int(box.id[0].item()) if has_ids else -(idx + 1)
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    x1 = max(0, min(x1, frame_width))
                    y1 = max(0, min(y1, frame_height))
                    x2 = max(0, min(x2, frame_width))
                    y2 = max(0, min(y2, frame_height))

                    box_width = x2 - x1
                    box_height = y2 - y1
                    if box_width <= 0 or box_height <= 0:
                        continue

                    area = box_width * box_height
                    detection_conf = float(box.conf[0].item())

                    person_region = frame[y1:y2, x1:x2]
                    gray_region = cv2.cvtColor(person_region, cv2.COLOR_BGR2GRAY)
                    sharpness = float(cv2.Laplacian(gray_region, cv2.CV_64F).var())

                    if track_id not in track_stats:
                        track_stats[track_id] = {"frames_seen": 0}
                    track_stats[track_id]["frames_seen"] += 1

                    people.append(
                        {
                            "track_id": track_id,
                            "box": (x1, y1, x2, y2),
                            "area": area,
                            "width": box_width,
                            "height": box_height,
                            "sharpness": sharpness,
                            "confidence": detection_conf,
                            "face": None,
                            "center_x": (x1 + x2) / 2.0,
                            "center_y": y1 + 0.38 * box_height,
                        }
                    )

            selected_person: dict[str, Any] | None = None

            if people:
                max_area = max(p["area"] for p in people)
                max_sharpness = max(p["sharpness"] for p in people)

                for person in people:
                    stats = track_stats[person["track_id"]]
                    area_score = person["area"] / max_area
                    sharpness_score = (
                        person["sharpness"] / max_sharpness if max_sharpness > 0 else 0.0
                    )
                    persistence_score = min(stats["frames_seen"] / PERSISTENCE_FRAMES, 1.0)

                    person["score"] = (
                        0.40 * area_score
                        + 0.25 * sharpness_score
                        + 0.15 * person["confidence"]
                        + 0.20 * persistence_score
                    )

                best_person = max(people, key=lambda p: p["score"])
                current_person = next(
                    (p for p in people if p["track_id"] == selected_track_id),
                    None,
                )

                if selected_track_id is None:
                    selected_person = best_person
                    selected_track_id = selected_person["track_id"]
                    selected_missing_frames = 0
                elif current_person is not None:
                    selected_missing_frames = 0
                    if (
                        best_person["track_id"] != selected_track_id
                        and best_person["score"] > current_person["score"] * switch_ratio
                    ):
                        selected_person = best_person
                        selected_track_id = selected_person["track_id"]
                    else:
                        selected_person = current_person
                else:
                    selected_missing_frames += 1
                    if selected_missing_frames >= MAX_MISSING_FRAMES:
                        selected_person = best_person
                        selected_track_id = selected_person["track_id"]
                        selected_missing_frames = 0

                if selected_person is not None:
                    x1, y1, x2, y2 = selected_person["box"]
                    person_w = x2 - x1
                    person_h = y2 - y1

                    # Run face detection only on the selected person periodically
                    if (
                        cached_face_track_id != selected_person["track_id"]
                        or frame_number % max(1, face_check_interval) == 1
                    ):
                        head_y2 = y1 + max(1, int(person_h * 0.65))
                        faces_in_person = detect_faces_in_region(
                            frame,
                            (x1, y1, x2, head_y2),
                            min_size=(24, 24),
                        )
                        primary_face = _pick_primary_face(faces_in_person)
                        cached_face_track_id = selected_person["track_id"]
                        if primary_face is not None and person_w > 0 and person_h > 0:
                            fx, fy, fw, fh = primary_face
                            cached_face_rel = (
                                (fx - x1) / person_w,
                                (fy - y1) / person_h,
                                fw / person_w,
                                fh / person_h,
                            )
                        else:
                            cached_face_rel = None
                    elif cached_face_rel is not None:
                        rx, ry, rw, rh = cached_face_rel
                        primary_face = (
                            int(x1 + rx * person_w),
                            int(y1 + ry * person_h),
                            max(1, int(rw * person_w)),
                            max(1, int(rh * person_h)),
                        )
                    else:
                        primary_face = None

                    selected_person["face"] = primary_face

                    if primary_face is not None:
                        fx, fy, fw, fh = primary_face
                        faces_detected_frames += 1
                        target_center_x = fx + fw / 2.0
                        # Keep face comfortably in the upper-middle third of the vertical frame
                        target_center_y = fy + fh * 0.9
                    else:
                        target_center_x = selected_person["center_x"]
                        target_center_y = selected_person["center_y"]

                    required_crop_height = max(
                        person_h * pad,
                        (person_w / aspect_ratio) * pad,
                    )
                    target_crop_height = max(
                        float(min_crop_height),
                        min(float(required_crop_height), float(max_crop_height)),
                    )
                else:
                    target_center_x = smoothed_center_x
                    target_center_y = smoothed_center_y
                    target_crop_height = smoothed_crop_height
            else:
                # Secondary fallback: detect faces directly when YOLO sees no full person
                full_frame_faces = detect_faces(frame, min_size=(36, 36))
                primary_face = _pick_primary_face(full_frame_faces)

                if primary_face is not None:
                    fx, fy, fw, fh = primary_face
                    faces_detected_frames += 1
                    target_center_x = fx + fw / 2.0
                    target_center_y = fy + fh * 0.85
                    target_crop_height = float(max_crop_height)
                else:
                    fallback_center_frames += 1
                    # Smoothly drift toward center if subject has been absent for > MAX_MISSING_FRAMES
                    if selected_track_id is not None:
                        selected_missing_frames += 1
                        if selected_missing_frames >= MAX_MISSING_FRAMES:
                            selected_track_id = None
                            selected_missing_frames = 0
                    if selected_track_id is None:
                        target_center_x = frame_width / 2.0
                        target_center_y = frame_height / 2.0
                        target_crop_height = float(max_crop_height)
                    else:
                        target_center_x = smoothed_center_x
                        target_center_y = smoothed_center_y
                        target_crop_height = smoothed_crop_height

            smoothed_center_x = smooth * target_center_x + (1.0 - smooth) * smoothed_center_x
            smoothed_center_y = smooth * target_center_y + (1.0 - smooth) * smoothed_center_y
            smoothed_crop_height = smooth * target_crop_height + (1.0 - smooth) * smoothed_crop_height

            crop_height = int(round(smoothed_crop_height)) & ~1
            crop_width = int(round(crop_height * aspect_ratio)) & ~1

            crop_height = max(2, min(crop_height, frame_height))
            crop_width = max(2, min(crop_width, frame_width))

            crop_x = int(round(smoothed_center_x - crop_width / 2.0))
            crop_y = int(round(smoothed_center_y - crop_height / 2.0))

            crop_x = max(0, min(crop_x, frame_width - crop_width))
            crop_y = max(0, min(crop_y, frame_height - crop_height))

            # Ensure a detected face or top of head is never clipped at the top edge
            if selected_person is not None and selected_person["face"] is not None:
                _, fy, _, fh = selected_person["face"]
                head_margin = max(12, int(fh * 0.35))
                if fy - head_margin < crop_y:
                    crop_y = max(0, fy - head_margin)

            cropped_frame = frame[
                crop_y : crop_y + crop_height,
                crop_x : crop_x + crop_width,
            ]
            vertical_frame = cv2.resize(
                cropped_frame,
                (out_w, out_h),
                interpolation=cv2.INTER_LINEAR,
            )

            try:
                assert ffmpeg_process.stdin is not None
                ffmpeg_process.stdin.write(vertical_frame.tobytes())
            except BrokenPipeError as error:
                raise RuntimeError("FFmpeg encoder terminated unexpectedly while piping frames.") from error

            if progress_interval > 0 and frame_number % progress_interval == 0:
                print(
                    f"Processed {frame_number}/{total_frames} frames | "
                    f"Track: {selected_track_id} | Crop: {crop_width}x{crop_height}",
                    flush=True,
                )

    finally:
        video.release()
        if ffmpeg_process is not None:
            if ffmpeg_process.stdin:
                try:
                    ffmpeg_process.stdin.close()
                except OSError:
                    pass
            return_code = ffmpeg_process.wait()
        else:
            return_code = 0

        stderr_file.close()
        ffmpeg_errors = ""
        if stderr_log_path.exists():
            ffmpeg_errors = stderr_log_path.read_text(encoding="utf-8", errors="replace").strip()
            stderr_log_path.unlink(missing_ok=True)

        if unload_after:
            unload_yolo_model()

    if return_code != 0:
        raise RuntimeError(
            f"FFmpeg smart-crop encoding failed (exit {return_code}): {ffmpeg_errors[-1500:]}"
        )

    if frame_number == 0:
        raise RuntimeError("No video frames were processed.")

    if not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError("Output video was not created correctly.")

    print("\nAdaptive smart cropping completed!")

    return {
        "status": "success",
        "input_path": str(src),
        "output_path": str(dst),
        "original_fps": round(original_fps, 2),
        "output_fps": round(original_fps, 2),
        "frames_processed": frame_number,
        "unique_tracking_ids": len(track_stats),
        "last_selected_track_id": selected_track_id,
        "faces_detected_frames": faces_detected_frames,
        "fallback_center_frames": fallback_center_frames,
        "resolution": f"{out_w}x{out_h}",
        "overlays_added": False,
        "message": "Adaptive vertical video created successfully!",
    }
