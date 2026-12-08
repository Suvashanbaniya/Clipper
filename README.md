# AI Movie Clipper – Automated Movie Shorts Generator

A modular, local-first AI video clipping and automation system that converts long-form videos or authorized YouTube URLs into vertical `9:16` (`1080x1920`) short-form MP4 clips with adaptive face/person tracking, synchronized burned-in subtitles, AI-generated metadata, n8n orchestration, and gated social media publishing.

---

## Key Features

- **Dual Input Support**: Local movie files (`input/movies/`) and authorized YouTube URLs (`url_processor.py`, `youtube_metadata.py`, `video_input.py`).
- **Video Inspection & Audio Extraction**: FFprobe metadata analysis and 16 kHz mono WAV extraction (`video_analyzer.py`, `audio_extractor.py`).
- **CUDA Whisper Transcription**: Speech-to-text with word-level timestamps, model caching, VRAM cleanup, and automatic CPU fallback (`transcriber.py`).
- **Local LLM Scene Detection (Ollama / Llama 3)**: Context-aware dialogue chunking, strict JSON validation, and natural segment-boundary snapping (`ollama_client.py`, `moment_analyzer.py`).
- **Intelligent Clip Ranking**: Multi-factor scoring (emotional impact, dialogue quality, completeness, engagement, duration fit) with overlap and duplicate suppression (`clip_selector.py`).
- **Smart 9:16 Vertical Cropping**: Combines YOLO11n + ByteTrack person tracking with OpenCV Haar-cascade face detection so subjects and faces stay smoothly framed (`smart_crop.py`, `face_detector.py`, `vertical_converter.py`).
- **Automatic Mobile Subtitles**: Word-grouped SRT and mobile-styled ASS subtitle generation burned directly into MP4 output via FFmpeg (`subtitle_generator.py`).
- **AI Metadata Generation**: Generates accurate titles, descriptions, hashtags, and platform-specific captions for YouTube Shorts, Instagram Reels, TikTok, and Facebook Reels (`metadata_generator.py`).
- **Flask REST API & SQLite Job Store**: Sync/async `/process` jobs, `/jobs/<id>` progress tracking, duplicate-processing prevention, and `/publish` safety gates (`api.py`, `utils/job_store.py`).
- **n8n Workflow Automation**: Importable workflows for webhook-driven processing, polling, and gated publishing (`workflows/`).

---

## Project Architecture

```text
├── config/
│   ├── __init__.py
│   └── settings.py                # Centralized .env-backed configuration
├── input/movies/                  # Local source videos
├── output/
│   ├── clips/                     # Extracted raw horizontal clips
│   ├── final/                     # Final 1080x1920 MP4 shorts with subtitles
│   ├── metadata/                  # Generated per-clip JSON metadata
│   └── subtitles/                 # Generated .srt and .ass subtitle files
├── python/
│   ├── api.py                     # Flask REST API for n8n & local clients
│   ├── main.py                    # End-to-end CLI pipeline & orchestrator
│   ├── video_input.py             # Local & authorized YouTube input resolution
│   ├── url_processor.py           # YouTube URL validation & ID extraction
│   ├── youtube_metadata.py        # YouTube Data API v3 metadata client
│   ├── video_analyzer.py          # FFprobe video/audio inspection
│   ├── audio_extractor.py         # FFmpeg 16 kHz mono WAV extractor
│   ├── transcriber.py             # CUDA Whisper transcription + word timestamps
│   ├── ollama_client.py           # Ollama HTTP client with retries & JSON mode
│   ├── moment_analyzer.py         # Chunked Llama 3 dialogue scene detection
│   ├── clip_selector.py           # Multi-factor ranking & overlap filtering
│   ├── clip_extractor.py          # FFmpeg clip cutting
│   ├── face_detector.py           # OpenCV frontal + profile face detection
│   ├── smart_crop.py              # YOLO11 + face-aware 9:16 adaptive crop
│   ├── vertical_converter.py      # Fast FFmpeg 9:16 fallback converter
│   ├── subtitle_generator.py      # SRT/ASS generation & FFmpeg subtitle burn
│   ├── metadata_generator.py      # Llama 3 titles, descriptions & hashtags
│   ├── social_publisher.py        # Official social APIs + dry-run/auth guard
│   ├── utils/
│   │   ├── gpu.py                 # CUDA memory monitoring & cleanup
│   │   └── job_store.py           # SQLite job state & duplicate prevention
│   └── test/                      # Unit & integration test suites
├── workflows/
│   ├── movie_clipper_automation.json
│   └── n8n_clip_ready_webhook.json
├── .env.example
├── requirements.txt
└── README.md
```

---

## Hardware Optimization (RTX 3050 6GB + 16GB RAM)

- Whisper defaults to the `base` model on CUDA FP16 and explicitly unloads VRAM (`unload_whisper_model()`) before LLM and YOLO stages.
- Ollama uses `llama3` (`num_ctx=4096`) with transcript chunking so long movies do not overflow context or memory.
- Smart cropping uses lightweight `yolo11n.pt` + ByteTrack on CUDA paired with fast grayscale Haar-cascade face checks on upper-body ROIs, then releases CUDA memory after the last clip.

---

## Installation & Setup (Windows PowerShell)

### 1. Prerequisites

- **Python 3.13**
- **FFmpeg & FFprobe** on system `PATH`
- **NVIDIA CUDA drivers** (for RTX GPU acceleration with PyTorch)
- **Ollama** installed and running (`http://localhost:11434`)
- **Docker Desktop** (optional, for running n8n)

Verify FFmpeg and Ollama in PowerShell:

```powershell
ffmpeg -version
ffprobe -version
ollama --version
```

### 2. Python Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note:** Ensure your PyTorch installation matches your CUDA runtime (`torch` with CUDA support if using an NVIDIA GPU).

### 3. Ollama & Llama 3 Setup

Start Ollama and pull `llama3`:

```powershell
ollama pull llama3
ollama list
```

### 4. Environment Configuration

Copy `.env.example` to `.env` and fill in only the settings you need:

```powershell
Copy-Item .env.example .env
```

Never commit `.env` or expose API keys/tokens.

### 5. Optional: Authorized YouTube Video Download Support

To process authorized YouTube URLs directly (in addition to metadata lookup), install `yt-dlp`:

```powershell
.\.venv\Scripts\pip.exe install yt-dlp
```

---

## Running the Application

### Option A: Process a Local Video via CLI

Place your movie in `input/movies/` (for example `input/movies/test_movie.mp4`) and run:

```powershell
.\.venv\Scripts\python.exe python\main.py --video input\movies\test_movie.mp4
```

Useful CLI flags:

```powershell
.\.venv\Scripts\python.exe python\main.py `
  --video input\movies\test_movie.mp4 `
  --min-duration 20 `
  --max-duration 60 `
  --max-clips 5 `
  --force
```

### Option B: Process an Authorized YouTube URL via CLI

Only use URLs you own or have explicit rights to process:

```powershell
.\.venv\Scripts\python.exe python\main.py `
  --url "https://www.youtube.com/watch?v=VIDEO_ID" `
  --authorized-url-download
```

### Option C: Start the Flask API Server (for n8n)

```powershell
.\.venv\Scripts\python.exe python\api.py
```

Verify health:

```powershell
Invoke-RestMethod -Uri http://localhost:5001/health -Method Get
```

### API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service, GPU/CUDA, FFmpeg, and Ollama status |
| `POST` | `/inspect` | Inspect local file (`filename`) or YouTube metadata (`youtube_url`) |
| `POST` | `/analyze` | Validate incoming metadata payload |
| `POST` | `/process` | Run full clipping pipeline (`async: true` returns `202` + `job_id`) |
| `GET` | `/jobs` | List recent pipeline jobs |
| `GET` | `/jobs/<job_id>` | Check job progress (`0-100%`), stage, and output clips |
| `GET` | `/publish/requirements` | Inspect official social API prerequisites |
| `POST` | `/publish` | Dry-run (default) or explicitly authorized clip upload |

---

## n8n Setup & Workflow Configuration

1. Start n8n (for example using Docker):

```powershell
docker run -it --rm `
  --name n8n `
  -p 5678:5678 `
  -v n8n_data:/home/node/.n8n `
  docker.n8n.io/n8nio/n8n
```

2. Open `http://localhost:5678`.
3. Import `workflows/movie_clipper_automation.json` and `workflows/n8n_clip_ready_webhook.json`.
4. Ensure the Flask API (`python\api.py`) is running on port `5001` (inside Docker, n8n reaches the host via `http://host.docker.internal:5001`).
5. Trigger the workflow webhook with a JSON body such as:

```json
{
  "filename": "test_movie.mp4",
  "publish_platform": "youtube_shorts",
  "dry_run": true,
  "authorized_publish": false
}
```

---

## Social Media Publishing & Platform Requirements

External uploads are **disabled by default** (`ALLOW_EXTERNAL_PUBLISH=false` and `dry_run=true`). Both `ALLOW_EXTERNAL_PUBLISH=true` in `.env` and `authorized=true` + `dry_run=false` in the request are required before any real upload runs.

| Platform | Official API | Requirements / Limitations |
| --- | --- | --- |
| **YouTube Shorts** | YouTube Data API v3 (`videos.insert`) | OAuth 2.0 `youtube.upload` scope; unverified Google OAuth apps restrict uploads to `private`; max 60s for Shorts. |
| **Instagram Reels** | Meta Instagram Graph API | Business/Creator account linked to a Facebook Page, App Review (`instagram_content_publish`), and a publicly reachable HTTPS `video_url`. |
| **Facebook Reels** | Meta Graph API (`video_reels`) | Facebook Page (not personal profiles), Page Access Token, and App Review (`pages_manage_posts`). |
| **TikTok** | TikTok Content Posting API v2 | Registered TikTok Developer App, App Audit/Review for `video.publish` (sandbox apps restrict posts to `SELF_ONLY`). |

---

## Running Tests

Run the unit test suite:

```powershell
.\.venv\Scripts\python.exe python\test\test_unit_core.py
```

Run the real local FFmpeg / Whisper / YOLO / subtitle integration tests:

```powershell
.\.venv\Scripts\python.exe python\test\test_integration_pipeline.py
```

---

## Troubleshooting

- **Ollama connection error**: Confirm `ollama serve` is running and `ollama list` shows `llama3`.
- **CUDA out of memory**: Lower `WHISPER_MODEL` to `tiny` or `base` in `.env`, and close GPU-heavy desktop apps while processing.
- **FFmpeg subtitle errors on Windows**: Ensure FFmpeg is built with `libass` (`ffmpeg -filters | Select-String ass`) and keep subtitle paths inside `output/subtitles/`.
- **n8n cannot reach `localhost:5001` from Docker**: Use `http://host.docker.internal:5001` in n8n HTTP Request nodes and verify Windows Firewall allows port `5001`.

## Known Limitations

- Whisper `base` may make minor transcription errors on heavy background music or overlapping dialogue; upgrading to `small` improves accuracy at higher VRAM cost.
- Haar-cascade face detection works best on clearly lit frontal/profile faces; extreme angles or heavy occlusion fall back smoothly to YOLO person framing or center cropping.
- Instagram Reels Graph API requires hosting the finished MP4 at a public HTTPS URL before Meta pulls it.
