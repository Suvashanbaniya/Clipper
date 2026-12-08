"""Whisper speech transcription with CUDA optimization and word-level timestamps."""

from pathlib import Path
from typing import Any

import torch
import whisper

from config.settings import get_settings
from utils.gpu import release_gpu_memory

_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _get_whisper_model(model_name: str, device: str) -> Any:
    key = (model_name, device)
    if key not in _MODEL_CACHE:
        print(f"Loading Whisper ({model_name}) on: {device}")
        _MODEL_CACHE[key] = whisper.load_model(model_name, device=device)
    return _MODEL_CACHE[key]


def unload_whisper_model() -> None:
    """Release cached Whisper models and reclaim CUDA VRAM."""
    if _MODEL_CACHE:
        _MODEL_CACHE.clear()
        release_gpu_memory()


def _format_segments(result: dict[str, Any]) -> list[dict[str, Any]]:
    language = result.get("language") or "en"
    segments: list[dict[str, Any]] = []

    for segment in result.get("segments", []):
        text = str(segment.get("text", "")).strip()
        if not text:
            continue

        words_payload = []
        for word_info in segment.get("words") or []:
            word_text = str(word_info.get("word", "")).strip()
            if not word_text:
                continue
            words_payload.append(
                {
                    "word": word_text,
                    "start": round(float(word_info.get("start", segment["start"])), 3),
                    "end": round(float(word_info.get("end", segment["end"])), 3),
                }
            )

        segments.append(
            {
                "start": round(float(segment["start"]), 3),
                "end": round(float(segment["end"]), 3),
                "text": text,
                "language": language,
                "words": words_payload,
            }
        )

    return segments


def transcribe_audio(
    audio_path: str,
    *,
    model_name: str | None = None,
    language: str | None = None,
    word_timestamps: bool = True,
    unload_after: bool = False,
) -> list[dict[str, Any]]:
    """Transcribe an audio file using Whisper with optional CUDA acceleration."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    settings = get_settings()
    chosen_model = (model_name or settings.whisper_model or "base").strip()
    chosen_language = (
        language if language is not None else settings.whisper_language
    ).strip() or None

    device = "cuda" if torch.cuda.is_available() else "cpu"

    transcribe_kwargs: dict[str, Any] = {
        "fp16": (device == "cuda"),
        "word_timestamps": word_timestamps,
    }
    if chosen_language:
        transcribe_kwargs["language"] = chosen_language

    try:
        model = _get_whisper_model(chosen_model, device)
        print("Transcribing audio...")
        result = model.transcribe(str(path), **transcribe_kwargs)
    except RuntimeError as error:
        # Handle CUDA out-of-memory on 6GB GPUs by releasing VRAM and falling back to CPU
        if device == "cuda" and "out of memory" in str(error).lower():
            print("CUDA out of memory during Whisper transcription; falling back to CPU.")
            unload_whisper_model()
            transcribe_kwargs["fp16"] = False
            model = _get_whisper_model(chosen_model, "cpu")
            result = model.transcribe(str(path), **transcribe_kwargs)
        else:
            raise
    finally:
        if unload_after:
            unload_whisper_model()

    return _format_segments(result)
