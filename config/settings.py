"""Centralized configuration for AI Movie Clipper."""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return float(value.strip())


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with hardware-tuned defaults."""

    project_root: Path = PROJECT_ROOT
    input_dir: Path = PROJECT_ROOT / "input" / "movies"
    output_dir: Path = PROJECT_ROOT / "output"
    clips_dir: Path = PROJECT_ROOT / "output" / "clips"
    final_dir: Path = PROJECT_ROOT / "output" / "final"
    subtitles_dir: Path = PROJECT_ROOT / "output" / "subtitles"
    metadata_dir: Path = PROJECT_ROOT / "output" / "metadata"
    temp_dir: Path = PROJECT_ROOT / "temp"
    db_path: Path = PROJECT_ROOT / "data" / "clipper.db"
    yolo_model_path: Path = PROJECT_ROOT / "yolo11n.pt"

    # YouTube & external APIs
    youtube_api_key: str = ""

    # Ollama local LLM
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"
    ollama_timeout_seconds: int = 120
    ollama_num_ctx: int = 4096

    # Whisper transcription (tuned for RTX 3050 6GB VRAM)
    whisper_model: str = "base"
    whisper_language: str = ""

    # Scene selection & ranking
    min_clip_duration: float = 20.0
    max_clip_duration: float = 60.0
    max_clips_per_video: int = 5
    max_overlap_ratio: float = 0.25

    # Video output (9:16 vertical MP4)
    output_width: int = 1080
    output_height: int = 1920
    output_fps: int = 30
    video_crf: int = 21
    video_preset: str = "medium"

    # Smart crop
    yolo_confidence: float = 0.25
    crop_padding: float = 1.15
    smoothing_factor: float = 0.14
    switch_threshold: float = 1.25

    # Subtitle styling
    subtitle_font: str = "Arial"
    subtitle_font_size: int = 54
    subtitle_margin_v: int = 260
    subtitle_words_per_line: int = 5

    # n8n automation
    n8n_webhook_url: str = "http://localhost:5678/webhook/clip-ready"
    n8n_webhook_secret: str = ""

    # Social publishing
    allow_external_publish: bool = False
    youtube_client_secrets_path: str = ""
    youtube_token_path: str = ""
    instagram_access_token: str = ""
    instagram_ig_user_id: str = ""
    facebook_access_token: str = ""
    facebook_page_id: str = ""
    tiktok_access_token: str = ""

    # Flask API
    api_host: str = "0.0.0.0"
    api_port: int = 5001

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for folder in (
            self.input_dir,
            self.clips_dir,
            self.final_dir,
            self.subtitles_dir,
            self.metadata_dir,
            self.temp_dir,
            self.db_path.parent,
        ):
            folder.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance populated from environment variables."""
    return Settings(
        youtube_api_key=_env_str("YOUTUBE_API_KEY", ""),
        ollama_base_url=_env_str("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        ollama_model=_env_str("OLLAMA_MODEL", "llama3"),
        ollama_timeout_seconds=_env_int("OLLAMA_TIMEOUT_SECONDS", 120),
        ollama_num_ctx=_env_int("OLLAMA_NUM_CTX", 4096),
        whisper_model=_env_str("WHISPER_MODEL", "base"),
        whisper_language=_env_str("WHISPER_LANGUAGE", ""),
        min_clip_duration=_env_float("MIN_CLIP_DURATION", 20.0),
        max_clip_duration=_env_float("MAX_CLIP_DURATION", 60.0),
        max_clips_per_video=_env_int("MAX_CLIPS_PER_VIDEO", 5),
        max_overlap_ratio=_env_float("MAX_OVERLAP_RATIO", 0.25),
        output_width=_env_int("OUTPUT_WIDTH", 1080),
        output_height=_env_int("OUTPUT_HEIGHT", 1920),
        output_fps=_env_int("OUTPUT_FPS", 30),
        video_crf=_env_int("VIDEO_CRF", 21),
        video_preset=_env_str("VIDEO_PRESET", "medium"),
        yolo_confidence=_env_float("YOLO_CONFIDENCE", 0.25),
        crop_padding=_env_float("CROP_PADDING", 1.15),
        smoothing_factor=_env_float("SMOOTHING_FACTOR", 0.14),
        switch_threshold=_env_float("SWITCH_THRESHOLD", 1.25),
        subtitle_font=_env_str("SUBTITLE_FONT", "Arial"),
        subtitle_font_size=_env_int("SUBTITLE_FONT_SIZE", 54),
        subtitle_margin_v=_env_int("SUBTITLE_MARGIN_V", 260),
        subtitle_words_per_line=_env_int("SUBTITLE_WORDS_PER_LINE", 5),
        n8n_webhook_url=_env_str("N8N_WEBHOOK_URL", "http://localhost:5678/webhook/clip-ready"),
        n8n_webhook_secret=_env_str("N8N_WEBHOOK_SECRET", ""),
        allow_external_publish=_env_bool("ALLOW_EXTERNAL_PUBLISH", False),
        youtube_client_secrets_path=_env_str("YOUTUBE_CLIENT_SECRETS_PATH", ""),
        youtube_token_path=_env_str("YOUTUBE_TOKEN_PATH", ""),
        instagram_access_token=_env_str("INSTAGRAM_ACCESS_TOKEN", ""),
        instagram_ig_user_id=_env_str("INSTAGRAM_IG_USER_ID", ""),
        facebook_access_token=_env_str("FACEBOOK_ACCESS_TOKEN", ""),
        facebook_page_id=_env_str("FACEBOOK_PAGE_ID", ""),
        tiktok_access_token=_env_str("TIKTOK_ACCESS_TOKEN", ""),
        api_host=_env_str("API_HOST", "0.0.0.0"),
        api_port=_env_int("API_PORT", 5001),
    )
