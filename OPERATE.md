# AI Movie Clipper – Features & Operations Guide (`OPERATE.md`)

This document explains all implemented features of **AI Movie Clipper** and provides step-by-step Windows PowerShell instructions to configure, run, automate with n8n, test, and safely publish clips.

---

## 1. Project Features

### Input & Source Handling
- **Local Video Ingestion** ([video_input.py](python/video_input.py)): Reads `.mp4`, `.mkv`, `.mov`, `.avi`, and `.webm` files from `input/movies/` or any provided local path.
- **Authorized YouTube URL Support** ([url_processor.py](python/url_processor.py), [youtube_metadata.py](python/youtube_metadata.py), [video_input.py](python/video_input.py)):
  - Validates `youtube.com` (`watch`, `shorts`, `live`, `embed`) and `youtu.be` URLs and extracts the 11-character video ID.
  - Fetches snippet and duration metadata via YouTube Data API v3 (`YOUTUBE_API_KEY`).
  - Supports downloading authorized YouTube videos via `yt-dlp` when explicitly permitted (`--authorized-url-download` or `authorized_download: true`).

### AI Analysis & Scene Ranking
- **Video Inspection & Audio Extraction** ([video_analyzer.py](python/video_analyzer.py), [audio_extractor.py](python/audio_extractor.py)):
  - Reads resolution, codecs, FPS, duration, file size, and audio properties via `ffprobe`.
  - Extracts 16 kHz mono PCM WAV audio via `ffmpeg`.
- **CUDA Speech Transcription** ([transcriber.py](python/transcriber.py)):
  - Transcribes audio using `openai-whisper` (default `base` model) on CUDA FP16 with CPU out-of-memory fallback.
  - Produces segment timestamps and word-level timestamps (`word_timestamps=True`) for tight subtitle sync.
- **Local LLM Scene Detection** ([ollama_client.py](python/ollama_client.py), [moment_analyzer.py](python/moment_analyzer.py)):
  - Sends overlapping transcript chunks to local Ollama (`llama3` by default) in structured JSON mode.
  - Identifies emotional, motivational, funny, dramatic, iconic, inspiring, suspenseful, and conversational scenes with context.
  - Expands short scenes cleanly along whole transcript segment boundaries to avoid mid-sentence cuts.
- **Intelligent Clip Ranking** ([clip_selector.py](python/clip_selector.py)):
  - Scores candidate clips on emotional impact, dialogue quality, context completeness, engagement potential, and duration fit.
  - Removes overlapping clips (`max_overlap_ratio=0.25`) and duplicate dialogue/titles, then selects the top-ranked clips.

### Video Processing, Smart Cropping & Subtitles
- **FFmpeg Clip Extraction** ([clip_extractor.py](python/clip_extractor.py)): Cuts selected segments accurately into H.264/AAC MP4 clips in `output/clips/`.
- **Face-Aware 9:16 Smart Cropping** ([smart_crop.py](python/smart_crop.py), [face_detector.py](python/face_detector.py), [vertical_converter.py](python/vertical_converter.py)):
  - Uses YOLO11n (`yolo11n.pt`) + ByteTrack person tracking combined with OpenCV Haar-cascade frontal/profile face detection to keep the active speaker/subject framed inside a smooth `1080x1920` (`9:16`) vertical viewport.
  - Falls back to full-frame face detection, smooth center framing, or FFmpeg center cropping (`convert_to_vertical`) when no subjects are detected.
- **Automatic Mobile Subtitles** ([subtitle_generator.py](python/subtitle_generator.py)):
  - Groups transcript words into short mobile-friendly lines, splitting cleanly across pauses (`max_gap_seconds=1.0`).
  - Generates both `.srt` and mobile-styled `.ass` files in `output/subtitles/` and burns `.ass` subtitles directly into the final `1080x1920` MP4 in `output/final/`.
- **AI Metadata Generation** ([metadata_generator.py](python/metadata_generator.py)):
  - Uses local Ollama (`llama3`, with deterministic fallback) to generate accurate titles, descriptions, hashtags, categories, and platform-specific captions saved to `output/metadata/`.

### Automation, Job Tracking & Publishing
- **6 GB VRAM Management** ([gpu.py](python/utils/gpu.py)): Unloads Whisper, Ollama (`keep_alive: 0`), and YOLO between stages so all models share a 6 GB GPU safely.
- **SQLite Job Store & Duplicate Prevention** ([job_store.py](python/utils/job_store.py)): Tracks job state (`queued`, `running`, `completed`, `failed`), stage, progress (`0–100%`), publish history, and source fingerprints in `data/clipper.db`.
- **Flask REST API** ([api.py](python/api.py)): Exposes sync/async processing, inspection, job polling, health checks, and gated publishing for n8n and local clients.
- **n8n Automation Workflows** ([movie_clipper_automation.json](workflows/movie_clipper_automation.json), [n8n_clip_ready_webhook.json](workflows/n8n_clip_ready_webhook.json)): Ready-to-import workflows for webhook triggering, `/inspect`, async `/process`, bounded `/jobs/<id>` polling, and dry-run/authorized publishing.
- **Auth-Gated Social Publishing** ([social_publisher.py](python/social_publisher.py)): Supports YouTube Shorts, Instagram Reels, Facebook Reels, and TikTok with `dry_run=true` by default and requires both `ALLOW_EXTERNAL_PUBLISH=true` and `authorized=true` for real uploads.

---

## 2. First-Time Setup (Windows PowerShell)

1. **Verify external tools**:
   ```powershell
   ffmpeg -version
   ffprobe -version
   ollama --version
   ollama list
   ```
   If `llama3` is not listed in Ollama:
   ```powershell
   ollama pull llama3
   ```

2. **Activate the virtual environment**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   *(Optional, only needed if downloading authorized YouTube URLs directly):*
   ```powershell
   .\.venv\Scripts\pip.exe install yt-dlp
   ```

3. **Configure environment variables**:
   Copy `.env.example` to `.env` if `.env` does not exist yet:
   ```powershell
   Copy-Item .env.example .env
   ```
   Key settings in `.env`:
   - `YOUTUBE_API_KEY`: YouTube Data API v3 key (optional, for YouTube metadata lookup)
   - `OLLAMA_BASE_URL` / `OLLAMA_MODEL`: Defaults to `http://localhost:11434` and `llama3`
   - `WHISPER_MODEL`: Defaults to `base`
   - `MIN_CLIP_DURATION` / `MAX_CLIP_DURATION` / `MAX_CLIPS_PER_VIDEO`: Defaults `20`, `60`, `5`
   - `ALLOW_EXTERNAL_PUBLISH`: Keep `false` until you explicitly intend to upload to social platforms

---

## 3. How to Operate the Project

### Mode 1: Command-Line Pipeline (Local Video)

Place your video in `input\movies\` (for example `input\movies\test_movie.mp4`) and run:

```powershell
.\.venv\Scripts\python.exe python\main.py --video input\movies\test_movie.mp4
```

Common options:
- `--min-duration 15` / `--max-duration 45`: Override clip length limits (seconds)
- `--max-clips 3`: Limit maximum number of ranked clips generated
- `--force`: Re-process even if the same video already has a completed job in `data/clipper.db`
- `--no-smart-crop`: Use fast FFmpeg center crop instead of YOLO + face tracking
- `--no-subtitles`: Skip burning `.ass` subtitles into the video (`.srt`/`.ass` files are still generated)
- `--no-llm-metadata`: Use deterministic metadata instead of calling Ollama
- `--notify-n8n`: Upload finished clips and metadata to `N8N_WEBHOOK_URL`
- `--keep-temp`: Keep intermediate `.wav` and unsubtitled vertical files in `temp/`

Example with custom options:
```powershell
.\.venv\Scripts\python.exe python\main.py `
  --video input\movies\test_movie.mp4 `
  --min-duration 15 `
  --max-duration 45 `
  --max-clips 2 `
  --force
```

**Where outputs are saved:**
- Raw horizontal clips: `output\clips\`
- Subtitle files (`.srt` & `.ass`): `output\subtitles\`
- Final `1080x1920` MP4 shorts: `output\final\`
- Per-clip metadata JSON: `output\metadata\`

---

### Mode 2: Command-Line Pipeline (Authorized YouTube URL)

Only run this on videos you own or have explicit rights to process (`yt-dlp` must be installed):

```powershell
.\.venv\Scripts\python.exe python\main.py `
  --url "https://www.youtube.com/watch?v=VIDEO_ID" `
  --authorized-url-download
```

---

### Mode 3: REST API + n8n Automation

1. **Start the Flask API server** (default port `5001`):
   ```powershell
   .\.venv\Scripts\python.exe python\api.py
   ```

2. **Check API, GPU, FFmpeg, and Ollama health**:
   ```powershell
   Invoke-RestMethod -Uri http://localhost:5001/health -Method Get
   ```

3. **Process a video via API**:
   ```powershell
   $body = @{
     filename = "test_movie.mp4"
     async = $true
     min_duration = 15
     max_duration = 45
     max_clips = 2
   } | ConvertTo-Json

   $resp = Invoke-RestMethod -Uri http://localhost:5001/process -Method Post -ContentType "application/json" -Body $body
   $resp
   ```

4. **Poll job progress**:
   ```powershell
   Invoke-RestMethod -Uri "http://localhost:5001/jobs/$($resp.job_id)" -Method Get
   ```

5. **Run with n8n (Docker)**:
   Start n8n:
   ```powershell
   docker run -it --rm `
     --name n8n `
     -p 5678:5678 `
     -v n8n_data:/home/node/.n8n `
     docker.n8n.io/n8nio/n8n
   ```
   Open `http://localhost:5678` and import:
   - `workflows/movie_clipper_automation.json` (end-to-end webhook → inspect → async process → poll → dry-run/authorized publish)
   - `workflows/n8n_clip_ready_webhook.json` (receives clips when `main.py --notify-n8n` runs)

   Trigger the main n8n webhook safely in dry-run mode:
   ```powershell
   $n8nBody = @{
     filename = "test_movie.mp4"
     publish_platform = "youtube_shorts"
     dry_run = $true
     authorized_publish = $false
   } | ConvertTo-Json

   Invoke-RestMethod -Uri http://localhost:5678/webhook/movie-clipper-start -Method Post -ContentType "application/json" -Body $n8nBody
   ```

---

### Mode 4: Safe Dry-Run vs. Authorized Social Publishing

By default, `/publish` runs in **dry-run mode** (`dry_run=true`) and never uploads externally.

1. **Test publishing safely (dry-run)**:
   ```powershell
   $pubBody = @{
     clip_path = "C:\Users\ACER\Desktop\Clipper - Copy\output\final\YOUR_CLIP.mp4"
     metadata_path = "C:\Users\ACER\Desktop\Clipper - Copy\output\metadata\YOUR_CLIP_metadata.json"
     platform = "youtube_shorts"
     dry_run = $true
     authorized = $false
   } | ConvertTo-Json

   Invoke-RestMethod -Uri http://localhost:5001/publish -Method Post -ContentType "application/json" -Body $pubBody
   ```

2. **Inspect platform API prerequisites**:
   ```powershell
   Invoke-RestMethod -Uri http://localhost:5001/publish/requirements -Method Get
   ```

3. **Real external upload** (only after configuring platform OAuth tokens / approved apps in `.env`):
   - Set `ALLOW_EXTERNAL_PUBLISH=true` in `.env`
   - Send `"dry_run": false, "authorized": true` (plus `access_token` for YouTube Shorts or `public_video_url` for Instagram Reels) to `POST /publish`.

---

## 4. Running Tests

Run unit tests (fast, mocked external services):
```powershell
.\.venv\Scripts\python.exe python\test\test_unit_core.py
```

Run local media integration tests (FFmpeg, Whisper CUDA, YOLO11n + face tracking, ASS subtitle burn-in):
```powershell
.\.venv\Scripts\python.exe python\test\test_integration_pipeline.py
```

Run individual legacy visual scripts headlessly:
```powershell
$env:HEADLESS_TEST="1"
.\.venv\Scripts\python.exe python\test\test_url_processor.py
.\.venv\Scripts\python.exe python\test\test_face_detection.py
.\.venv\Scripts\python.exe python\test\test_yolo_detection.py
.\.venv\Scripts\python.exe python\test\test_smart_crop.py
```
