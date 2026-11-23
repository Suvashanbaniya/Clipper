
import cv2
import torch
import subprocess
from pathlib import Path
from ultralytics import YOLO


# --------------------------------------------------
# 1. Main function
# --------------------------------------------------

def smart_crop_video(
    input_path,
    output_path,
    model_path="yolo11n.pt",
    confidence=0.25,
    padding=1.10,
    smoothing_factor=0.15,
    switch_threshold=1.25,
    output_width=1080,
    output_height=1920,
    progress_interval=100
):
    """
    Detect people, select a prominent character, and
    create a vertical video with adaptive camera framing.

    Detection boxes are NOT drawn on the final video.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)

    # Check whether the input video exists
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input video not found: {input_path}"
        )

    # Make sure the output directory exists
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Output must have a 9:16 aspect ratio
    if abs(output_width / output_height - 9 / 16) > 0.001:
        raise ValueError(
            "Output dimensions must have a 9:16 aspect ratio."
        )

    # --------------------------------------------------
    # 2. Select GPU or CPU
    # --------------------------------------------------

    device = 0 if torch.cuda.is_available() else "cpu"

    print(
        "Using device:",
        torch.cuda.get_device_name(0) if device == 0 else "CPU"
    )

    # --------------------------------------------------
    # 3. Load YOLO model
    # --------------------------------------------------

    print("\nLoading YOLO model...")

    # Resolve relative model paths from the project root
    if not Path(model_path).is_absolute():
        project_root = Path(__file__).resolve().parent.parent
        model_path = project_root / model_path

    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"YOLO model not found: {model_path}"
        )

    model = YOLO(str(model_path))

    # --------------------------------------------------
    # 4. Open input video
    # --------------------------------------------------

    video = cv2.VideoCapture(str(input_path))

    if not video.isOpened():
        raise RuntimeError(
            "Could not open the input video."
        )

   

    try:

        frame_width = int(
            video.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        frame_height = int(
            video.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        original_fps = video.get(
            cv2.CAP_PROP_FPS
        )

        total_frames = int(
            video.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if frame_width <= 0 or frame_height <= 0:
            raise RuntimeError(
                "Invalid input video dimensions."
            )

        if original_fps <= 0:
            original_fps = 30

        print("\nInput video information:")
        print("Width:", frame_width)
        print("Height:", frame_height)
        print("FPS:", original_fps)
        print("Total frames:", total_frames)

        # --------------------------------------------------
        # 5. Calculate maximum possible vertical crop
        # --------------------------------------------------

        # A 9:16 frame has a width-to-height ratio of 9/16
        aspect_ratio = output_width / output_height

        # Find the largest 9:16 crop that fits in the source
        max_crop_height = min(
            frame_height,
            int(frame_width / aspect_ratio)
        )

        max_crop_width = int(
            max_crop_height * aspect_ratio
        )

        # Avoid extremely tight crops when a person is small
        min_crop_height = min(
            max_crop_height,
            max(240, int(max_crop_height * 0.45))
        )

        print("\nMaximum crop:")
        print("Width:", max_crop_width)
        print("Height:", max_crop_height)

        # --------------------------------------------------
        # 6. Prepare H.264 output using FFmpeg
        # --------------------------------------------------
        ffmpeg_process = None
        ffmpeg_command = [
    "ffmpeg", "-y",

    # Input 1: Processed video frames from Python
    "-f", "rawvideo",
    "-vcodec", "rawvideo",
    "-pix_fmt", "bgr24",
    "-s", f"{output_width}x{output_height}",
    "-r", str(original_fps),
    "-i", "-",

    # Input 2: Original video (we need its audio)
    "-i", str(input_path),

    # Select video from input 1 and audio from input 2
    "-map", "0:v:0",
    "-map", "1:a?",

    # Video encoding
    "-c:v", "libx264",
    "-preset", "fast",
    "-crf", "23",
    "-pix_fmt", "yuv420p",

    # Audio encoding
    "-c:a", "aac",
    "-b:a", "192k",

    "-shortest",
    "-movflags", "+faststart",

    str(output_path)
]

        ffmpeg_process = subprocess.Popen(
            ffmpeg_command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        print("\nFFmpeg H.264 encoder started...")

        # --------------------------------------------------
        # 7. Tracking information
        # --------------------------------------------------

        # Statistics for each YOLO tracking ID
        frame_number = 0
        
        track_stats = {}

        selected_track_id = None

        # Number of frames the selected person has been missing
        selected_missing_frames = 0

        # Allow a short disappearance before switching people
        MAX_MISSING_FRAMES = 15

        # Initial camera position
        smoothed_center_x = frame_width / 2
        smoothed_center_y = frame_height / 2

        # Initial camera crop size
        smoothed_crop_height = max_crop_height

        # Used to measure how consistently a person appears
        PERSISTENCE_FRAMES = 60

       

        print("\nStarting adaptive person tracking...")

        # --------------------------------------------------
        # 8. Process every frame
        # --------------------------------------------------

        while True:

            success, frame = video.read()

            if not success:
                break

            frame_number += 1

            # Detect and track people
            results = model.track(
                source=frame,
                persist=True,
                classes=[0],
                conf=confidence,
                tracker="bytetrack.yaml",
                device=device,
                verbose=False
            )

            result = results[0]

            people = []

            # --------------------------------------------------
            # 9. Collect person detections
            # --------------------------------------------------

            if (
                result.boxes is not None
                and result.boxes.id is not None
            ):

                for box in result.boxes:

                    track_id = int(
                        box.id[0].item()
                    )

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].tolist()
                    )

                    # Keep coordinates inside the source frame
                    x1 = max(0, min(x1, frame_width))
                    y1 = max(0, min(y1, frame_height))
                    x2 = max(0, min(x2, frame_width))
                    y2 = max(0, min(y2, frame_height))

                    box_width = x2 - x1
                    box_height = y2 - y1

                    if box_width <= 0 or box_height <= 0:
                        continue

                    # Calculate the person's bounding-box area
                    area = box_width * box_height

                    # Detection confidence
                    detection_confidence = float(
                        box.conf[0].item()
                    )

                    # Measure sharpness of the detected person
                    person_region = frame[
                        y1:y2,
                        x1:x2
                    ]

                    gray_region = cv2.cvtColor(
                        person_region,
                        cv2.COLOR_BGR2GRAY
                    )

                    sharpness = cv2.Laplacian(
                        gray_region,
                        cv2.CV_64F
                    ).var()

                    # Centre of the detected person
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2

                    # Create statistics for new tracking IDs
                    if track_id not in track_stats:

                        track_stats[track_id] = {
                            "frames_seen": 0
                        }

                    track_stats[track_id]["frames_seen"] += 1

                    people.append({
                        "track_id": track_id,
                        "box": (x1, y1, x2, y2),
                        "area": area,
                        "width": box_width,
                        "height": box_height,
                        "sharpness": sharpness,
                        "confidence": detection_confidence,
                        "center_x": center_x,
                        "center_y": center_y
                    })

            # --------------------------------------------------
            # 10. Select the most prominent person
            # --------------------------------------------------

            if people:

                max_area = max(
                    person["area"] for person in people
                )

                max_sharpness = max(
                    person["sharpness"] for person in people
                )

                for person in people:

                    stats = track_stats[
                        person["track_id"]
                    ]

                    # Normalize person size
                    area_score = (
                        person["area"] / max_area
                    )

                    # Normalize sharpness
                    if max_sharpness > 0:

                        sharpness_score = (
                            person["sharpness"] / max_sharpness
                        )

                    else:
                        sharpness_score = 0

                    # Reward people who remain visible consistently
                    persistence_score = min(
                        stats["frames_seen"] / PERSISTENCE_FRAMES,
                        1.0
                    )

                    # Combine the selection measurements
                    person["score"] = (
                        0.40 * area_score
                        + 0.25 * sharpness_score
                        + 0.15 * person["confidence"]
                        + 0.20 * persistence_score
                    )

                # Find the highest-scoring person
                best_person = max(
                    people,
                    key=lambda person: person["score"]
                )

                # Check whether the current person is still visible
                current_person = next(
                    (
                        person for person in people
                        if person["track_id"] == selected_track_id
                    ),
                    None
                )

                # Select the first detected person
                if selected_track_id is None:

                    selected_person = best_person

                    selected_track_id = (
                        selected_person["track_id"]
                    )

                    selected_missing_frames = 0

                # Keep following the current person
                elif current_person is not None:

                    selected_missing_frames = 0

                    # Switch only when another person scores higher
                    if (
                        best_person["track_id"] != selected_track_id
                        and best_person["score"]
                        > current_person["score"] * switch_threshold
                    ):

                        selected_person = best_person

                        selected_track_id = (
                            selected_person["track_id"]
                        )

                    else:

                        selected_person = current_person

                # Current person temporarily disappeared
                else:

                    selected_missing_frames += 1

                    if (
                        selected_missing_frames
                        >= MAX_MISSING_FRAMES
                    ):

                        selected_person = best_person

                        selected_track_id = (
                            selected_person["track_id"]
                        )

                        selected_missing_frames = 0

                    else:

                        selected_person = None

                # --------------------------------------------------
                # 11. Calculate adaptive camera framing
                # --------------------------------------------------

                if selected_person is not None:

                    x1, y1, x2, y2 = (
                        selected_person["box"]
                    )

                    person_width = x2 - x1
                    person_height = y2 - y1

                    target_center_x = (
                        selected_person["center_x"]
                    )

                    target_center_y = (
                        selected_person["center_y"]
                    )

                    # Add breathing room around the person.
                    #
                    # The crop must be tall enough to contain
                    # the person's height AND width.
                    required_crop_height = max(
                        person_height * padding,
                        (person_width / aspect_ratio) * padding
                    )

                    # Keep the crop within allowed dimensions
                    target_crop_height = max(
                        min_crop_height,
                        min(
                            required_crop_height,
                            max_crop_height
                        )
                    )

                else:

                    # Keep the previous camera framing briefly
                    target_center_x = smoothed_center_x
                    target_center_y = smoothed_center_y
                    target_crop_height = smoothed_crop_height

            else:

                # No people detected: preserve previous framing
                target_center_x = smoothed_center_x
                target_center_y = smoothed_center_y
                target_crop_height = smoothed_crop_height

                if selected_track_id is not None:
                    selected_missing_frames += 1

                    if (
                        selected_missing_frames
                        >= MAX_MISSING_FRAMES
                    ):
                        selected_track_id = None
                        selected_missing_frames = 0

            # --------------------------------------------------
            # 12. Smooth camera movement and zoom
            # --------------------------------------------------

            smoothed_center_x = (
                smoothing_factor * target_center_x
                + (1 - smoothing_factor) * smoothed_center_x
            )

            smoothed_center_y = (
                smoothing_factor * target_center_y
                + (1 - smoothing_factor) * smoothed_center_y
            )

            smoothed_crop_height = (
                smoothing_factor * target_crop_height
                + (1 - smoothing_factor) * smoothed_crop_height
            )

            # Calculate current crop dimensions
            crop_height = int(
                smoothed_crop_height
            )

            crop_width = int(
                crop_height * aspect_ratio
            )

            # Safety: never exceed the source dimensions
            crop_height = min(
                crop_height,
                frame_height
            )

            crop_width = min(
                crop_width,
                frame_width
            )

            # --------------------------------------------------
            # 13. Keep crop inside the original video
            # --------------------------------------------------

            crop_x = int(
                smoothed_center_x - crop_width / 2
            )

            crop_y = int(
                smoothed_center_y - crop_height / 2
            )

            crop_x = max(
                0,
                min(crop_x, frame_width - crop_width)
            )

            crop_y = max(
                0,
                min(crop_y, frame_height - crop_height)
            )

            # Extract the selected camera view
            cropped_frame = frame[
                crop_y:crop_y + crop_height,
                crop_x:crop_x + crop_width
            ]

            # Resize the camera view to final dimensions
            vertical_frame = cv2.resize(
                cropped_frame,
                (output_width, output_height),
                interpolation=cv2.INTER_LINEAR
            )

            # IMPORTANT:
            # We write the original cropped footage.
            # We do NOT draw YOLO boxes or tracking lines.
            # Send the cropped frame to FFmpeg as raw bytes
            ffmpeg_process.stdin.write(vertical_frame.tobytes())

            # --------------------------------------------------
            # 14. Display processing progress
            # --------------------------------------------------

            if (
                progress_interval > 0
                and frame_number % progress_interval == 0
            ):

                print(
                    f"Processed {frame_number}/{total_frames} frames"
                )

                print(
                    "Selected person ID:",
                    selected_track_id
                )

                print(
                    "Crop size:",
                    crop_width,
                    "x",
                    crop_height
                )
    finally:

        # Release the input video
        video.release()

        # Finish FFmpeg encoding
        if ffmpeg_process is not None:

            if ffmpeg_process.stdin:
                ffmpeg_process.stdin.close()

            ffmpeg_process.wait()
        # Make sure frames were actually processed
        if frame_number == 0:
            raise RuntimeError("No video frames were processed.")

        # Verify that the output file exists and is not empty
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("Output video was not created correctly.")

        # --------------------------------------------------
        # 15. Return processing results
        # --------------------------------------------------

        print("\nAdaptive smart cropping completed!")

        return {
            "status": "success",
            "input_path": str(input_path),
            "output_path": str(output_path),
            "original_fps": round(original_fps, 2),
            "output_fps": round(original_fps, 2),
            "frames_processed": frame_number,
            "unique_tracking_ids": len(track_stats),
            "last_selected_track_id": selected_track_id,
            "resolution": f"{output_width}x{output_height}",
            "overlays_added": False,
            "message": "Adaptive vertical video created successfully!"
        }
