"""OpenCV Haar-cascade face detection (frontal + left/right profile) with deduplication."""

import cv2


frontal_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
profile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_profileface.xml"
)


def _box_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax + aw, bx + bw)
    inter_y2 = min(ay + ah, by + bh)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    union_area = aw * ah + bw * bh - inter_area
    return inter_area / max(1, union_area)


def _deduplicate_faces(
    faces: list[tuple[int, int, int, int]],
    iou_threshold: float = 0.35,
) -> list[tuple[int, int, int, int]]:
    # Prefer larger face boxes first
    sorted_faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for face in sorted_faces:
        if all(_box_iou(face, existing) < iou_threshold for existing in kept):
            kept.append(face)
    return kept


def detect_faces(
    frame,
    min_size: tuple[int, int] = (36, 36),
) -> list[tuple[int, int, int, int]]:
    """Detect frontal and profile faces in a BGR frame and return (x, y, w, h) tuples."""
    if frame is None or frame.size == 0:
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    all_faces: list[tuple[int, int, int, int]] = []

    if not frontal_cascade.empty():
        frontal_faces = frontal_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=min_size,
        )
        all_faces.extend(tuple(map(int, box)) for box in frontal_faces)

    if not profile_cascade.empty():
        profile_faces = profile_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=min_size,
        )
        all_faces.extend(tuple(map(int, box)) for box in profile_faces)

        flipped_gray = cv2.flip(gray, 1)
        flipped_faces = profile_cascade.detectMultiScale(
            flipped_gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=min_size,
        )
        frame_width = gray.shape[1]
        for (x, y, width, height) in flipped_faces:
            original_x = int(frame_width - x - width)
            all_faces.append((original_x, int(y), int(width), int(height)))

    return _deduplicate_faces(all_faces)


def detect_faces_in_region(
    frame,
    region_box: tuple[int, int, int, int],
    min_size: tuple[int, int] = (28, 28),
) -> list[tuple[int, int, int, int]]:
    """Detect faces inside an (x1, y1, x2, y2) region and return frame-space (x, y, w, h)."""
    x1, y1, x2, y2 = region_box
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return []
    local_faces = detect_faces(roi, min_size=min_size)
    return [(x1 + fx, y1 + fy, fw, fh) for (fx, fy, fw, fh) in local_faces]
