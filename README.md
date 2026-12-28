# Podclip

**Turn 2-hour podcasts into viral short-form clips — automatically, on your own machine or GitHub Actions, for pennies.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Apple Silicon & CPU](https://img.shields.io/badge/whisper-MLX%20%7C%20faster--whisper-brightgreen.svg)](#transcription-backends)
[![BYO LLM](https://img.shields.io/badge/LLM-Ollama%20Cloud%20%7C%20Gemini%20%7C%20OpenAI--compat-orange.svg)](#bring-your-own-llm)

Podclip is an open-source Python CLI that ingests podcast episodes (RSS, audio, video, or YouTube), finds the funniest and most shareable moments, builds **Cold-Open hooks**, generates **word-level captions** and **visual cues**, and hands you clean, structured assets ready for short-form publishing — without paying $50+/month for closed cloud SaaS tools.

---

## Table of Contents

- [Why Podclip?](#why-podclip)
- [Key Features](#key-features)
- [5-Minute Quickstart](#5-minute-quickstart)
- [Architecture: Code vs. LLM Responsibilities](#architecture-code-vs-llm-responsibilities)
- [Clip Discovery, Ranking & Quality](#clip-discovery-ranking--quality)
- [High-Throughput Fast Mode](#high-throughput-fast-mode)
- [Transcription Backends](#transcription-backends)
- [LLM Execution Modes](#llm-execution-modes-api--cli--agent)
- [Talk Podcasts vs. Roleplay & Fiction Shows](#talk-podcasts-vs-roleplay--fiction-shows)
- [Active Speaker Detection & 9:16 Reframing](#active-speaker-detection--916-reframing)
- [Review & Approval Workflow](#review--approval-workflow)
- [Export Modes](#export-modes)
- [GitHub Actions Automation](#github-actions-automation)
- [CLI Reference](#cli-reference)
- [Configuration Reference](#configuration-reference)
- [Development & Tests](#development--tests)

---

## Why Podclip?

Most AI clipping platforms charge steep monthly subscriptions, lock your media in proprietary dashboards, struggle with multi-speaker banter, and break completely on recurring shows or scripted/roleplay casts.

Podclip takes a different approach:

- **Own your pipeline:** Pure Python CLI with a clean, neutral intermediate format (`clip_manifest.json`). No bloated web UI, no vendor lock-in.
- **Pennies per episode:** Runs transcription locally (`mlx-whisper` on Apple Silicon or `faster-whisper` on CPU) and pairs with ultra-cheap, swappable LLMs (defaults to `glm-5.3-flash` on Ollama Cloud, or switch to Gemini 2.5 Flash / OpenAI in one line).
- **Zero-server automation:** Backfill 100+ old episodes locally on your Mac, then let **GitHub Actions** process every new RSS episode automatically via webhook.
- **Never bloats your Git repo:** Full audio/video files are downloaded temporarily, processed, and deleted automatically (and blocked by `.gitignore`).

---

## Key Features

| Feature | Description |
|---------|-------------|
| **Any Input Source** | RSS feeds (auto GUID dedup), local audio (`.mp3`, `.wav`, `.m4a`), local video (`.mp4`, `.mov`, `.mkv`), YouTube URLs/playlists via `yt-dlp` |
| **High-Throughput Fast Mode** | Process 232 episodes in ~20-30 sec each with YouTube transcript fast-path, clip-only downloads, and hardware encoding |
| **Smart Energy Pre-Filtering** | Detects local audio energy and laughter bursts before calling an LLM, cutting token usage and focusing on high-engagement moments |
| **Viral Scoring + Cold-Open Mode** | Scores candidate clips 0–10, writes titles and social copy, and suggests punchy **2–4 second Cold-Open hooks** from elsewhere in the episode |
| **Word-Level Captions & Visual Cues** | Generates tight word-chunked captions (`.srt` + `.json` + `.ass`) and structured `visual_cues` (`punch_zoom`, `callout_card`, `broll_query`) |
| **Active Speaker Detection** | 9:16 reframing with lip-motion scoring and editorial shot planning for multi-person podcast videos |
| **Speaker vs. Character Awareness** | Works for **Talk Podcasts** and **Roleplay/Fiction Shows**, decoupling human voice from character |
| **Human-in-the-Loop Review** | Approve clips, tweak titles, or override assignments in **Google Sheets** or **local CSV** |
| **Pluggable Exporters & Webhooks** | Export 9:16 video clip plans, StoryPipe production assets, and fire webhooks to n8n/Metricool |

---

## 5-Minute Quickstart

### 1. Install

Requires **Python 3.10+** and **`ffmpeg`** on your `PATH`.

```bash
git clone https://github.com/iamthamanic/podclip.git
cd podclip
python3 -m venv .venv
source .venv/bin/activate

# Apple Silicon Mac (fast local MLX transcription):
pip install -e ".[mlx]"

# Linux / CPU / GitHub Actions:
pip install -e ".[whisper,sheets]"
```

### 2. Configure

```bash
cp .env.example .env
cp config.example.yaml config.yaml
```

Set your LLM credentials in `.env`:

```env
LLM_BASE_URL=https://ollama.com/v1
LLM_API_KEY=your-api-key
LLM_MODEL=glm-5.3-flash
```

> **Bring Your Own LLM:** Want to use **Gemini 2.5 Flash**, **OpenAI**, or a **local Ollama** instance? Just swap `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` — no code changes required.

### 3. Analyze an Episode

```bash
# Single episode analysis
podclip analyze \
  --input ./episode_012.mp4 \
  --podcast-mode talk \
  --out ./manifests/ep012.json

# From YouTube URL
podclip analyze \
  --input "https://youtube.com/watch?v=XXXXX" \
  --podcast-mode talk \
  --out ./manifests/yt_ep.json

# Batch process YouTube playlist (fast mode)
podclip youtube-batch \
  --playlist "https://youtube.com/playlist?list=XXXXX" \
  --out-dir ./manifests \
  --fast-youtube \
  --podcast-mode talk
```

### 4. Export Clips with Rendered Video

```bash
podclip export \
  --manifest ./manifests/ep012.json \
  --media ./episode_012.mp4 \
  --mode video_clip \
  --render \
  --out ./out/ep012_clips
```

---

## Architecture: Code vs. LLM Responsibilities

Podclip cleanly separates **deterministic code** from **LLM intelligence**:

| Step | What Decides | Handled By |
|------|-------------|-----------|
| **1. Media Acquisition** | Download, cache, extract audio | Python + ffmpeg (deterministic) |
| **2. Audio Pre-Filter** | Flag high-energy windows (laughter, volume spikes) | NumPy signal analysis (deterministic) |
| **3. Transcription** | Word-level timing, segment boundaries | Whisper (mlx/faster-whisper) or YouTube subtitles |
| **4. Speaker Matching** | Map audio to enrolled real speakers | Voice-DB embeddings (deterministic) |
| **5. Role/Character Tagging** | Assign spoken character per line (roleplay mode only) | **LLM** (prompt-based) |
| **6. Clip Discovery** | Find viral moments, score 0–10, suggest Cold-Opens | **LLM** (prompt-based) |
| **7. Visual Cues** | `punch_zoom`, `callout_card`, `broll_query` suggestions | **LLM** (prompt-based) |
| **8. Scene Context** | Extract GM/narrator setting, props, staging (StoryPipe) | **LLM** (prompt-based) |
| **9. Caption Generation** | Word-chunk timing, line wrapping, ASS styling | Python (deterministic) |
| **10. Active Speaker Crop** | 9:16 reframing, shot planning, speaker switching | OpenCV + MediaPipe (deterministic) |
| **11. Video Rendering** | Concat, crop, overlay, burn-in captions | ffmpeg + hardware encoding (deterministic) |

### What the LLM Decides

The LLM is called for **creative/contextual decisions** that require understanding content:

1. **Role Tagging (roleplay mode):** Which character is speaking each line? Is it OOC table talk?
2. **Clip Scoring (0–10):** How viral/funny/shareable is this moment?
3. **Cold-Open Selection:** Which 2–4s punch would hook viewers before a slow build?
4. **Title & Caption Copy:** Viral-optimized titles and social captions
5. **Visual Cues:** When to zoom, what callout cards to show, B-roll search queries
6. **Scene Context (StoryPipe):** Background setting, character staging, props needed, performance direction

### What Code Decides

Everything else is deterministic Python/ffmpeg:

- Transcript segmentation and word timing
- Energy window detection (laughter bursts, volume spikes)
- Speaker embedding matching
- Clip deduplication (overlapping segment detection)
- Caption chunking and ASS subtitle generation
- Active speaker lip-motion analysis and crop planning
- Video rendering with hardware acceleration

---

## Clip Discovery, Ranking & Quality

### How Chunking Works

Long episodes (1–2+ hours) are split into overlapping chunks for LLM analysis:

| Config Key | Default | Description |
|------------|---------|-------------|
| `llm.chunk_max_chars` | 9000 | Max characters per LLM chunk |
| `llm.chunk_overlap_segments` | 6 | Segments overlap between chunks to catch cross-boundary clips |

### Typical Output Per Episode

For a 2-hour podcast episode:

| Metric | Typical Range |
|--------|---------------|
| Transcript segments | 400–800 |
| LLM chunks processed | 8–15 |
| Candidate clips found | 15–40 |
| High-scoring clips (≥7.0) | 5–15 |
| Clips with Cold-Opens | 3–8 |

### Pre-Filter Energy Hints

Before LLM calls, the pre-filter scans audio for high-engagement windows:

```yaml
prefilter:
  enabled: true
  window_seconds: 20.0    # Scan window size
  step_seconds: 5.0       # Slide step
  min_score: 0.55         # Energy threshold (0–1)
```

The pre-filter detects:
- **Volume spikes** relative to episode average
- **Laughter bursts** (rapid 150ms sub-frames exceeding 1.6× global RMS)
- **Crest factor** (peak-to-RMS ratio indicating dynamic moments)

These energy windows are passed as hints to the LLM, focusing attention on high-engagement moments.

### Clip Deduplication

Clips are deduplicated by their `segment_ids` tuple — if two LLM chunks suggest the same transcript segments, only one clip is kept. Cross-chunk overlap ensures clips spanning chunk boundaries are caught.

---

## High-Throughput Fast Mode

For processing large podcast archives (e.g., 232 German YouTube episodes of ~80 min each), Podclip includes optimizations that can achieve **~20–30 seconds per episode** on Apple Silicon Macs (M4 Pro recommended):

### Key Optimizations

| Optimization | Flag | Description |
|--------------|------|-------------|
| **YouTube Transcript Fast-Path** | `--transcript-source auto\|youtube\|whisper` | Fetches existing YouTube subtitles (~1-2s), runs Whisper only on selected clips |
| **Clip-Only Video Downloads** | `--fast-youtube` | Downloads only 30-90s clip sections via `yt-dlp --download-sections` |
| **Hardware Encoding** | `--video-encoder auto\|videotoolbox\|libx264` | Uses `h264_videotoolbox` on Apple Silicon for GPU-accelerated encoding |
| **Crop Presets** | `--crop-mode active_speaker\|center\|left\|right` | Skip face detection with fixed crops for single-camera shows |
| **Frame Stride** | `--frame-stride N` | Sample every Nth frame for faster active-speaker detection |
| **Parallel Pipeline** | `--discovery-workers`, `--download-workers`, `--render-workers` | Overlap stages for maximum throughput |

### Full YouTube Playlist Batch (Apple Silicon M4 Pro)

```bash
podclip youtube-batch \
  --playlist "https://www.youtube.com/playlist?list=YOUR_PLAYLIST" \
  --out-dir ./output \
  --fast-youtube \
  --youtube-video \
  --youtube-resolution 720 \
  --export-mode video_clip \
  --render \
  --video-encoder auto \
  --discovery-workers 4 \
  --download-workers 2 \
  --render-workers 4 \
  --crop-mode center \
  --cleanup-after \
  --podcast-mode talk
```

### Maximum Speed (Fixed-Camera Podcasts)

```bash
podclip youtube-batch \
  --playlist "..." \
  --out-dir ./output \
  --fast-youtube \
  --youtube-video \
  --export-mode video_clip \
  --render \
  --crop-mode center \
  --frame-stride 5 \
  --discovery-workers 5 \
  --render-workers 6 \
  --cleanup-after
```

### Performance Expectations

| Hardware | Mode | Throughput |
|----------|------|------------|
| M4 Pro (14-core) | Full pipeline with `--fast-youtube` | ~20-30 sec/episode |
| M4 Pro (14-core) | Discovery only (no render) | ~5-10 sec/episode |
| Linux (8-core) + libx264 | Full pipeline | ~60-90 sec/episode |

---

## Transcription Backends

| Backend | Install | Best For |
|---------|---------|----------|
| `auto` | Detects available | Default — picks `mlx` on Apple Silicon, `faster-whisper` elsewhere |
| `mlx` | `pip install 'podclip[mlx]'` | Apple Silicon Macs (fastest local option) |
| `faster-whisper` | `pip install 'podclip[whisper]'` | Linux, Intel Macs, GitHub Actions |
| `mock` | Built-in | Tests and offline dry-runs (synthetic transcript) |

### MLX (Apple Silicon GPU Acceleration)

Fast transcription using Apple's MLX framework on M1/M2/M3/M4 Macs:

```bash
pip install 'podclip[mlx]'
podclip analyze --input ./episode.mp3 --out ./manifest.json --backend mlx
```

The default model `large-v3-turbo` maps to `mlx-community/whisper-large-v3-turbo`.

### faster-whisper (CPU/CUDA)

Cross-platform backend using CTranslate2:

```bash
pip install 'podclip[whisper]'
podclip analyze --input ./episode.mp3 --out ./manifest.json --backend faster-whisper
```

### Configure via YAML

```yaml
transcribe:
  backend: auto  # auto | mlx | faster-whisper | mock
  model: large-v3-turbo
  language: de
```

---

## LLM Execution Modes (`api` | `cli` | `agent`)

### 1. `api` (Default)

Calls any OpenAI-compatible endpoint:

```bash
export LLM_BASE_URL=https://ollama.com/v1
export LLM_API_KEY=your-key
export LLM_MODEL=glm-5.3-flash

podclip analyze --input ./ep.mp4 --out ./manifest.json
```

**Supported providers:** Ollama Cloud, Google Gemini, OpenAI, any OpenAI-compatible API

### 2. `cli` (Local CLI Subprocess)

Delegates LLM calls to a locally installed CLI tool:

```bash
podclip analyze \
  --input ./ep.mp4 \
  --llm-mode cli \
  --llm-cli-cmd "gemini -m {model}" \
  --model gemini-2.5-flash \
  --out ./manifest.json
```

### 3. `agent` (IDE Agent Handoff)

For IDE agents (Cursor, Claude Code, etc.):

```bash
podclip analyze \
  --input ./ep.mp4 \
  --llm-mode agent \
  --agent-dir ./agent_tasks \
  --out ./manifest.json
```

**Workflow:**
1. Podclip runs deterministic steps, writes prompts to `<agent_dir>/prompts/`
2. Exits with code `2` (tasks pending)
3. IDE agent writes responses to `<agent_dir>/responses/`
4. Re-run same command to complete

Check status: `podclip agent-status ./agent_tasks`

---

## Talk Podcasts vs. Roleplay & Fiction Shows

### `--podcast-mode talk` (Default for interviews, talk shows)

- `character` automatically equals `speaker_name`
- No OOC filtering, no role tagging
- LLM focuses 100% on viral clips, Cold-Opens, and visual cues

### `--podcast-mode roleplay` (For DnD, RPGs, fiction podcasts)

- Real speakers can play different characters across episodes
- LLM tags each line with spoken character
- OOC lines can be excluded from exports

```bash
# Enroll a real speaker once
podclip voice enroll \
  --speaker-name "Max" \
  --speaker-id max \
  --campaign season-1 \
  --character "Faruk" \
  --audio ./samples/max_clean.wav

# Bind same speaker to new character
podclip voice bind --speaker-id max --campaign season-2 --character "Borum"
```

---

## Active Speaker Detection & 9:16 Reframing

For multi-person podcast videos, Podclip automatically:

1. **Detects hard scene cuts** (spatial L1 diff + HSV histogram correlation)
2. **Tracks faces** (OpenCV YuNet detector with Haar fallback)
3. **Scores lip motion** (MediaPipe FaceLandmarker inner-lip MAR + jawOpen delta)
4. **Weights by audio** (local RMS speech activity — silence doesn't steal focus)
5. **Plans editorial cuts** (minimum hold duration, switch hysteresis, locked median-cx framing)

The result: clean multi-cam hard cuts centered on the active speaker, zero seasick panning.

**Requirements:** `pip install opencv-python-headless mediapipe`

```yaml
video_clip:
  active_speaker: true
  min_hold_seconds: 1.8
  switch_hysteresis: 1.25
```

Disable with `--no-active-speaker` or `--crop-mode center` for static crop.

---

## Review & Approval Workflow

### Option A: Local CSV (Zero Setup)

```bash
podclip sheet export-csv --manifest ./manifest.json --csv ./review.csv
# Edit CSV: set "status" to "approved" or "rejected"
podclip sheet import-csv --manifest ./manifest.json --csv ./review.csv
```

### Option B: Google Sheets

```bash
export GOOGLE_SHEET_ID=your-sheet-id
export GOOGLE_SERVICE_ACCOUNT_JSON=path/to/credentials.json

podclip sheet sync --manifest ./manifest.json --direction push
# Edit in Sheets...
podclip sheet sync --manifest ./manifest.json --direction pull
```

---

## Export Modes

### `video_clip` — 9:16 Short-Form Video

```bash
podclip export \
  --manifest ./manifest.json \
  --media ./episode.mp4 \
  --mode video_clip \
  --render \
  --only-approved \
  --out ./clips
```

**Outputs:** `video_clip_plan.json`, `captions.srt/.json/.ass`, `metadata.json`, `{slug}.mp4`

### `storypipe` — Animation Production Assets

```bash
podclip export \
  --manifest ./manifest.json \
  --media ./episode.mp4 \
  --mode storypipe \
  --storypipe-mode cartoon \
  --out ./storypipe_assets
```

---

## GitHub Actions Automation

Podclip ships with `.github/workflows/podclip.yml` for automatic processing.

### Trigger via n8n/Make/Zapier

```http
POST https://api.github.com/repos/<owner>/<repo>/dispatches
Authorization: Bearer <GITHUB_PAT>
```

```json
{
  "event_type": "new-episode",
  "client_payload": {
    "rss_url": "https://example.com/feed.xml",
    "episode_url": "https://cdn.example.com/ep105.mp3",
    "episode_id": "ep_105"
  }
}
```

### Required Repository Secrets

| Secret | Required | Purpose |
|--------|----------|---------|
| `LLM_API_KEY` | Yes | API key for LLM provider |
| `LLM_BASE_URL` | No | OpenAI-compatible base URL |
| `LLM_MODEL` | No | Model name |
| `GOOGLE_SHEET_ID` | No | Google Sheets sync |
| `GOOGLE_SERVICE_ACCOUNT_JSON` | No | Google Sheets auth |
| `WEBHOOK_URL` | No | n8n/Metricool webhook |

---

## CLI Reference

| Command | Description |
|---------|-------------|
| `podclip analyze` | Analyze a single episode (local file, URL, RSS, or YouTube) |
| `podclip youtube-batch` | Batch-process a YouTube playlist with fast-mode optimizations |
| `podclip backfill` | Batch-process an RSS feed with GUID deduplication |
| `podclip enrich-scenes` | Extract GM scene context for top clips (StoryPipe) |
| `podclip export` | Export clips via pluggable exporter (`video_clip`, `storypipe`) |
| `podclip voice enroll` | Enroll a real speaker into Voice-DB |
| `podclip voice bind` | Map speaker to character for a campaign |
| `podclip voice list` | List enrolled speakers and bindings |
| `podclip sheet export-csv` | Export candidates to local CSV |
| `podclip sheet import-csv` | Import approvals from local CSV |
| `podclip sheet sync` | Push/pull with Google Sheets |
| `podclip agent-status` | Inspect `--llm-mode agent` task status |

### Common Flags

| Flag | Commands | Description |
|------|----------|-------------|
| `--input` | analyze | Local file, HTTP URL, or YouTube URL |
| `--playlist` | youtube-batch | YouTube playlist URL |
| `--rss` | analyze, backfill | RSS feed URL |
| `--fast-youtube` | youtube-batch | Enable clip-only downloads and YouTube transcript fast-path |
| `--podcast-mode` | analyze, backfill, youtube-batch | `talk` or `roleplay` |
| `--backend` | analyze, backfill | Transcription backend |
| `--llm-mode` | analyze, backfill, enrich-scenes | `api`, `cli`, or `agent` |
| `--render` | export, youtube-batch | Render final MP4 |
| `--crop-mode` | export, youtube-batch | `active_speaker`, `center`, `left`, `right` |
| `--video-encoder` | export, youtube-batch | `auto`, `videotoolbox`, `libx264` |
| `--only-approved` | export | Export only approved clips |

---

## Configuration Reference

See `config.example.yaml` for full reference. Key sections:

### `llm`
```yaml
llm:
  mode: "api"            # api | cli | agent
  base_url: "https://ollama.com/v1"
  model: "glm-5.3-flash"
  chunk_max_chars: 9000
  chunk_overlap_segments: 6
  temperature: 0.2
```

### `transcribe`
```yaml
transcribe:
  backend: "auto"        # auto | mlx | faster-whisper | mock
  model: "large-v3-turbo"
  language: "de"
```

### `video_clip`
```yaml
video_clip:
  aspect_ratio: "9:16"
  width: 1080
  height: 1920
  active_speaker: true
  min_hold_seconds: 1.8
  switch_hysteresis: 1.25
```

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `LLM_BASE_URL` | OpenAI-compatible API base URL |
| `LLM_API_KEY` | LLM API key |
| `LLM_MODEL` | LLM model name |
| `PODCLIP_TRANSCRIBE_BACKEND` | Transcription backend |
| `GOOGLE_SHEET_ID` | Google Sheets ID |
| `WEBHOOK_URL` | Webhook endpoint |

---

## The Neutral `clip_manifest.json` Format

Everything flows through `clip_manifest.json`:

```json
{
  "schema_version": "1.0",
  "campaign_id": "season-1",
  "clips": [
    {
      "clip_id": "clip_001",
      "status": "approved",
      "score": 9.4,
      "title": "The 10-Second Negotiation Mistake",
      "cold_open": { "start": 1842.1, "end": 1845.3 },
      "lines": [...],
      "visual_cues": [
        { "start": 412.0, "end": 414.2, "type": "punch_zoom", "intensity": 0.12 }
      ]
    }
  ]
}
```

---

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

### Optional Dependencies

| Extra | Packages | Purpose |
|-------|----------|---------|
| `mlx` | mlx-whisper | Apple Silicon transcription |
| `whisper` | faster-whisper | CPU/GPU transcription |
| `sheets` | gspread, google-auth | Google Sheets sync |
| `yt` | yt-dlp | YouTube download |
| `video` | opencv-python-headless, mediapipe | Active speaker detection |
| `dev` | pytest, jsonschema | Development & testing |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
