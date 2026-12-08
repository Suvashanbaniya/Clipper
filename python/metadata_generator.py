"""AI-powered short-form metadata generator using local Ollama (Llama 3)."""

import re
from typing import Any

from ollama_client import ask_ollama, extract_json_object


def _clean_hashtag(tag: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "", tag.lstrip("#").strip())
    if not cleaned:
        return ""
    return f"#{cleaned}"


def _fallback_metadata(clip: dict[str, Any], source_title: str | None = None) -> dict[str, Any]:
    title = str(clip.get("suggested_title") or clip.get("hook") or "Memorable Scene")[:80]
    category = str(clip.get("category") or "drama").strip().lower()
    summary = str(clip.get("dialogue_summary") or clip.get("reason") or title).strip()
    source_note = f" From: {source_title}." if source_title else ""
    description = f"{summary}{source_note}".strip()
    hashtags = ["#MovieClips", "#Shorts", f"#{category.capitalize()}", "#Cinema"]
    tags_line = " ".join(hashtags)

    return {
        "title": title,
        "description": description,
        "hashtags": hashtags,
        "category": category,
        "platforms": {
            "youtube_shorts": {
                "title": f"{title} #Shorts"[:100],
                "description": f"{description}\n\n{tags_line}".strip(),
                "tags": [h.lstrip("#") for h in hashtags],
            },
            "instagram_reels": {
                "caption": f"{title}\n\n{description}\n\n{tags_line}".strip(),
            },
            "tiktok": {
                "caption": f"{title} — {summary} {tags_line}"[:300],
            },
            "facebook_reels": {
                "description": f"{title}\n\n{description}\n\n{tags_line}".strip(),
            },
        },
        "generated_by": "fallback",
    }


def generate_clip_metadata(
    clip: dict[str, Any],
    *,
    source_title: str | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Generate validated titles, descriptions, hashtags, and platform captions for a clip."""
    dialogue_text = str(clip.get("dialogue_text") or "").strip()
    category = str(clip.get("category") or "general").strip()
    summary = str(clip.get("dialogue_summary") or clip.get("reason") or "").strip()
    suggested_title = str(clip.get("suggested_title") or clip.get("hook") or "").strip()

    if not use_llm:
        return _fallback_metadata(clip, source_title=source_title)

    prompt = f"""You are a social media editor creating metadata for a short vertical video clip.
Write accurate, engaging metadata grounded ONLY in the clip information below. Do not invent plot points, spoilers, or unrelated hashtags.

Clip Category: {category}
Suggested Title: {suggested_title}
Scene Summary: {summary}
Source Video Title: {source_title or "Unknown"}
Clip Dialogue:
{dialogue_text[:1500]}

Return ONLY valid JSON with this exact schema:
{{
    "title": "Catchy accurate title under 75 characters",
    "description": "1-2 sentence accurate description of the clip",
    "hashtags": ["#MovieClips", "#Cinema", "#Shorts", "#DramaticScene"],
    "category": "{category}",
    "youtube_shorts_title": "Title under 90 chars including #Shorts",
    "instagram_caption": "Engaging Instagram Reels caption with hashtags",
    "tiktok_caption": "Concise TikTok caption under 220 chars with hashtags",
    "facebook_description": "Facebook Reels description with hashtags"
}}
"""

    try:
        raw = ask_ollama(prompt, expect_json=True, temperature=0.35)
        data = extract_json_object(raw)
    except Exception as error:
        print(f"Metadata LLM fallback triggered: {error}")
        return _fallback_metadata(clip, source_title=source_title)

    title = str(data.get("title") or suggested_title or "Movie Highlight").strip()[:80]
    description = str(data.get("description") or summary or title).strip()
    out_category = str(data.get("category") or category).strip().lower()

    raw_hashtags = data.get("hashtags") or []
    hashtags: list[str] = []
    if isinstance(raw_hashtags, list):
        for item in raw_hashtags:
            cleaned = _clean_hashtag(str(item))
            if cleaned and cleaned not in hashtags:
                hashtags.append(cleaned)
    if not hashtags:
        hashtags = ["#MovieClips", "#Shorts", f"#{out_category.capitalize()}"]
    hashtags = hashtags[:8]
    tags_line = " ".join(hashtags)

    yt_title = str(data.get("youtube_shorts_title") or f"{title} #Shorts").strip()[:100]
    ig_caption = str(data.get("instagram_caption") or f"{title}\n\n{description}\n\n{tags_line}").strip()
    tt_caption = str(data.get("tiktok_caption") or f"{title} {tags_line}").strip()[:300]
    fb_desc = str(data.get("facebook_description") or f"{title}\n\n{description}\n\n{tags_line}").strip()

    return {
        "title": title,
        "description": description,
        "hashtags": hashtags,
        "category": out_category,
        "platforms": {
            "youtube_shorts": {
                "title": yt_title,
                "description": f"{description}\n\n{tags_line}".strip(),
                "tags": [h.lstrip("#") for h in hashtags],
            },
            "instagram_reels": {"caption": ig_caption},
            "tiktok": {"caption": tt_caption},
            "facebook_reels": {"description": fb_desc},
        },
        "generated_by": "ollama",
    }
