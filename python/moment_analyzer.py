"""Dialogue-aware AI scene detection using local Ollama (Llama 3) and clip ranking."""

import json
from pathlib import Path
from typing import Any

from clip_selector import rank_and_select_clips
from config.settings import get_settings
from ollama_client import ask_ollama, extract_json_object


ALLOWED_CATEGORIES = {
    "emotional",
    "motivational",
    "funny",
    "iconic",
    "dramatic",
    "conversation",
    "inspiring",
    "suspense",
    "general",
}


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _chunk_segments(
    segments: list[dict[str, Any]],
    chunk_size: int = 50,
    overlap: int = 8,
) -> list[tuple[int, list[dict[str, Any]]]]:
    """Split long transcripts into overlapping windows so LLM context limits are respected."""
    if len(segments) <= chunk_size:
        return [(0, segments)]

    chunks: list[tuple[int, list[dict[str, Any]]]] = []
    step = max(1, chunk_size - overlap)
    for start_idx in range(0, len(segments), step):
        window = segments[start_idx : start_idx + chunk_size]
        if window:
            chunks.append((start_idx, window))
        if start_idx + chunk_size >= len(segments):
            break
    return chunks


def _build_scene_prompt(
    segments: list[dict[str, Any]],
    offset: int,
    min_duration: float,
    max_duration: float,
) -> str:
    lines = []
    for local_idx, seg in enumerate(segments):
        global_idx = offset + local_idx
        lines.append(
            f"[{global_idx}] ({float(seg['start']):.2f}s - {float(seg['end']):.2f}s) {seg['text']}"
        )
    dialogue_block = "\n".join(lines)

    return f"""You are an expert film editor and short-form content director.
Analyze the movie dialogue transcript below and identify up to 5 compelling, standalone scenes suitable for vertical short-form clips ({int(min_duration)}s to {int(max_duration)}s).

Prioritize:
- Emotional scenes, dramatic confrontations, and character interactions
- Motivational or inspiring speeches
- Funny moments and witty exchanges
- Iconic or memorable quotes with clear context

Evaluation criteria:
1. Understand dialogue meaning, emotional arc, and context before/after lines.
2. Prefer complete thoughts/conversations that make sense standalone without needing the rest of the movie.
3. Do NOT start or end in the middle of a sentence if neighboring segments complete it.
4. Use ONLY exact segment numbers shown in square brackets.
5. Never invent dialogue, segment indices, or timestamps.
6. Return an empty moments list if no worthwhile moments exist in this section.

Return ONLY valid JSON matching this exact schema:
{{
    "moments": [
        {{
            "start_segment": 0,
            "end_segment": 5,
            "category": "dramatic",
            "dialogue_summary": "Brief factual summary of what happens in this dialogue",
            "reason": "Why this scene works as a compelling standalone short",
            "suggested_title": "Short, engaging hook title (max 60 chars)",
            "quality_score": 8,
            "emotional_impact": 8,
            "dialogue_quality": 8,
            "context_completeness": 9,
            "engagement_potential": 8
        }}
    ]
}}

Allowed categories: emotional, motivational, funny, iconic, dramatic, conversation, inspiring, suspense.

MOVIE DIALOGUE:
{dialogue_block}
"""


def _expand_to_segment_bounds(
    segments: list[dict[str, Any]],
    start_idx: int,
    end_idx: int,
    video_duration: float,
    min_duration: float,
    max_duration: float,
) -> tuple[int, int, float, float] | None:
    """Expand short selections along natural segment boundaries without mid-sentence cuts."""
    left = start_idx
    right = end_idx

    start_time = max(0.0, float(segments[left]["start"]))
    end_time = min(video_duration, float(segments[right]["end"]))

    # Expand symmetrically to whole transcript segments until min_duration is reached
    while (end_time - start_time) < min_duration and (left > 0 or right < len(segments) - 1):
        can_expand_left = left > 0
        can_expand_right = right < len(segments) - 1

        if can_expand_left and can_expand_right:
            left_gap = start_time - float(segments[left - 1]["start"])
            right_gap = float(segments[right + 1]["end"]) - end_time
            if right_gap <= left_gap:
                right += 1
            else:
                left -= 1
        elif can_expand_right:
            right += 1
        elif can_expand_left:
            left -= 1

        new_start = max(0.0, float(segments[left]["start"]))
        new_end = min(video_duration, float(segments[right]["end"]))
        if (new_end - new_start) > max_duration:
            break
        start_time, end_time = new_start, new_end

    # If still slightly short (e.g., sparse dialogue), pad cleanly within video bounds
    if (end_time - start_time) < min_duration:
        deficit = min_duration - (end_time - start_time)
        pad_before = min(start_time, deficit / 2.0)
        start_time = max(0.0, start_time - pad_before)
        remaining = min_duration - (end_time - start_time)
        end_time = min(video_duration, end_time + remaining)
        if (end_time - start_time) < min_duration:
            start_time = max(0.0, end_time - min_duration)

    # Trim from the end segment-by-segment if a selection exceeded max_duration
    while (end_time - start_time) > max_duration and right > left:
        right -= 1
        end_time = min(video_duration, float(segments[right]["end"]))

    if (end_time - start_time) > max_duration:
        end_time = start_time + max_duration

    if (end_time - start_time) < min_duration:
        return None

    return left, right, round(start_time, 3), round(end_time, 3)


def analyze_moments(
    transcript_path: str,
    video_duration: float,
    min_duration: float | None = None,
    max_duration: float | None = None,
    max_clips: int | None = None,
) -> list[dict[str, Any]]:
    """Analyze transcript with Llama 3, validate responses, and rank selected clips."""
    settings = get_settings()
    min_dur = float(min_duration if min_duration is not None else settings.min_clip_duration)
    max_dur = float(max_duration if max_duration is not None else settings.max_clip_duration)
    top_n = int(max_clips if max_clips is not None else settings.max_clips_per_video)

    path = Path(transcript_path)
    if not path.is_file():
        raise FileNotFoundError(f"Transcript file not found: {transcript_path}")

    with path.open("r", encoding="utf-8") as file:
        segments = json.load(file)

    if not isinstance(segments, list) or not segments:
        return []

    if video_duration < min_dur:
        print(
            f"Video duration ({video_duration:.2f}s) is shorter than minimum clip duration ({min_dur:.2f}s)."
        )
        return []

    chunks = _chunk_segments(segments)
    raw_candidates: list[dict[str, Any]] = []

    print(f"Llama 3 is analyzing movie dialogue across {len(chunks)} chunk(s)...")

    for offset, chunk in chunks:
        prompt = _build_scene_prompt(chunk, offset, min_dur, max_dur)
        response = ask_ollama(prompt, expect_json=True)
        parsed = extract_json_object(response)

        moments_list = parsed.get("moments", [])
        if not isinstance(moments_list, list):
            continue

        for moment in moments_list:
            if not isinstance(moment, dict):
                continue

            start_idx = moment.get("start_segment")
            end_idx = moment.get("end_segment")

            if not _is_strict_int(start_idx) or not _is_strict_int(end_idx):
                continue
            if start_idx < 0 or end_idx >= len(segments) or start_idx > end_idx:
                continue

            bounds = _expand_to_segment_bounds(
                segments,
                start_idx,
                end_idx,
                float(video_duration),
                min_dur,
                max_dur,
            )
            if bounds is None:
                continue

            left, right, start_time, end_time = bounds
            dialogue_text = " ".join(
                str(seg.get("text", "")).strip() for seg in segments[left : right + 1]
            ).strip()

            category = str(moment.get("category", "general")).strip().lower()
            if category not in ALLOWED_CATEGORIES:
                category = "general"

            suggested_title = str(
                moment.get("suggested_title") or moment.get("hook") or "Memorable Movie Moment"
            ).strip()[:100]

            raw_candidates.append(
                {
                    "start": start_time,
                    "end": end_time,
                    "start_segment": left,
                    "end_segment": right,
                    "category": category,
                    "dialogue_summary": str(moment.get("dialogue_summary", "")).strip(),
                    "reason": str(moment.get("reason", "")).strip(),
                    "suggested_title": suggested_title,
                    "hook": suggested_title,
                    "dialogue_text": dialogue_text,
                    "quality_score": moment.get("quality_score", 6),
                    "emotional_impact": moment.get("emotional_impact", moment.get("quality_score", 6)),
                    "dialogue_quality": moment.get("dialogue_quality", moment.get("quality_score", 6)),
                    "context_completeness": moment.get("context_completeness", moment.get("quality_score", 6)),
                    "engagement_potential": moment.get("engagement_potential", moment.get("quality_score", 6)),
                }
            )

    return rank_and_select_clips(
        raw_candidates,
        min_duration=min_dur,
        max_duration=max_dur,
        max_clips=top_n,
        max_overlap_ratio=settings.max_overlap_ratio,
    )
