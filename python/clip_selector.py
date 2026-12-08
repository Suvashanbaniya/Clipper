"""Intelligent multi-factor clip ranking, deduplication, and overlap filtering."""

from difflib import SequenceMatcher
from typing import Any


DEFAULT_WEIGHTS = {
    "emotional_impact": 0.25,
    "dialogue_quality": 0.25,
    "context_completeness": 0.20,
    "engagement_potential": 0.20,
    "duration_fit": 0.10,
}


def _clamp_score(value: Any, default: float = 5.0) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(10.0, numeric))


def _compute_duration_fit(duration: float, min_duration: float, max_duration: float) -> float:
    """Score duration on 0..10 favoring the sweet spot of 25-50s for vertical shorts."""
    if duration < min_duration or duration > max_duration:
        return 0.0
    ideal_mid = min(45.0, (min_duration + max_duration) / 2.0)
    span = max(1.0, (max_duration - min_duration) / 2.0)
    distance = abs(duration - ideal_mid) / span
    return round(max(4.0, 10.0 - 4.0 * distance), 2)


def _overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter_start = max(a_start, b_start)
    inter_end = min(a_end, b_end)
    if inter_end <= inter_start:
        return 0.0
    inter = inter_end - inter_start
    min_len = max(0.001, min(a_end - a_start, b_end - b_start))
    return inter / min_len


def _is_duplicate_text(text_a: str, text_b: str, threshold: float = 0.80) -> bool:
    if not text_a or not text_b:
        return False
    ratio = SequenceMatcher(None, text_a.lower().strip(), text_b.lower().strip()).ratio()
    return ratio >= threshold


def score_candidate_clip(
    candidate: dict[str, Any],
    *,
    min_duration: float = 20.0,
    max_duration: float = 60.0,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute weighted ranking scores (0..10) for a single candidate clip."""
    w = weights or DEFAULT_WEIGHTS
    duration = float(candidate["end"]) - float(candidate["start"])

    base_quality = _clamp_score(candidate.get("quality_score"), 6.0)
    emotional = _clamp_score(candidate.get("emotional_impact"), base_quality)
    dialogue = _clamp_score(candidate.get("dialogue_quality"), base_quality)
    completeness = _clamp_score(candidate.get("context_completeness"), base_quality)
    engagement = _clamp_score(candidate.get("engagement_potential"), base_quality)
    duration_fit = _compute_duration_fit(duration, min_duration, max_duration)

    weighted_sum = (
        w.get("emotional_impact", 0.25) * emotional
        + w.get("dialogue_quality", 0.25) * dialogue
        + w.get("context_completeness", 0.20) * completeness
        + w.get("engagement_potential", 0.20) * engagement
        + w.get("duration_fit", 0.10) * duration_fit
    )

    # Blend in optional visual quality (0..10) if available from smart-crop pre-analysis
    visual_quality = candidate.get("visual_quality")
    if visual_quality is not None:
        vq = _clamp_score(visual_quality, 7.0)
        final_score = 0.90 * weighted_sum + 0.10 * vq
    else:
        vq = None
        final_score = weighted_sum

    # Slight penalty if clip starts/ends with obvious mid-sentence fragment
    transcript_text = str(candidate.get("dialogue_text", "")).strip()
    if transcript_text and transcript_text[-1] not in ".!?\"'":
        final_score = max(0.0, final_score - 0.3)

    scored = dict(candidate)
    scored["duration"] = round(duration, 2)
    scored["scores"] = {
        "emotional_impact": round(emotional, 2),
        "dialogue_quality": round(dialogue, 2),
        "context_completeness": round(completeness, 2),
        "engagement_potential": round(engagement, 2),
        "duration_fit": round(duration_fit, 2),
        **({"visual_quality": round(vq, 2)} if vq is not None else {}),
    }
    scored["quality_score"] = round(final_score, 2)
    return scored


def rank_and_select_clips(
    candidates: list[dict[str, Any]],
    *,
    min_duration: float = 20.0,
    max_duration: float = 60.0,
    max_clips: int = 5,
    max_overlap_ratio: float = 0.25,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Score, deduplicate, filter overlaps, and return top-N ranked clips."""
    if max_clips <= 0:
        return []

    scored_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        start = float(candidate["start"])
        end = float(candidate["end"])
        duration = end - start
        if duration < min_duration or duration > max_duration:
            continue
        scored_candidates.append(
            score_candidate_clip(
                candidate,
                min_duration=min_duration,
                max_duration=max_duration,
                weights=weights,
            )
        )

    scored_candidates.sort(key=lambda item: item["quality_score"], reverse=True)

    selected: list[dict[str, Any]] = []
    for candidate in scored_candidates:
        overlaps = any(
            _overlap_ratio(
                candidate["start"],
                candidate["end"],
                chosen["start"],
                chosen["end"],
            )
            > max_overlap_ratio
            for chosen in selected
        )
        if overlaps:
            continue

        duplicate = any(
            _is_duplicate_text(
                candidate.get("dialogue_text", ""),
                chosen.get("dialogue_text", ""),
            )
            or _is_duplicate_text(
                candidate.get("suggested_title", ""),
                chosen.get("suggested_title", ""),
                threshold=0.85,
            )
            for chosen in selected
        )
        if duplicate:
            continue

        selected.append(candidate)
        if len(selected) >= max_clips:
            break

    # Assign final rank and restore chronological display order if desired? Keep rank order!
    for rank, clip in enumerate(selected, start=1):
        clip["rank"] = rank

    return selected
