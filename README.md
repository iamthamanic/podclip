# Podclip

**Turn 2-hour podcasts into viral short-form clips — automatically, on your own machine or GitHub Actions, for pennies.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Apple Silicon & CPU](https://img.shields.io/badge/whisper-MLX%20%7C%20faster--whisper-brightgreen.svg)](#5-minute-quickstart)
[![BYO LLM](https://img.shields.io/badge/LLM-Ollama%20Cloud%20%7C%20Gemini%20%7C%20OpenAI--compat-orange.svg)](#bring-your-own-llm)

Podclip is an open-source Python CLI and GitHub Action that ingests podcast episodes (RSS, audio, video, or YouTube), finds the funniest and most shareable moments, builds **Cold-Open hooks**, generates **word-level captions** and **visual cues**, and hands you clean, structured assets ready for short-form publishing — without paying $50+/month for closed cloud SaaS tools.

---

## Why Podclip?

Most AI clipping platforms charge steep monthly subscriptions, lock your media in proprietary dashboards, struggle with multi-speaker banter, and break completely on recurring shows or scripted/roleplay casts.

Podclip takes a different approach:

- **Own your pipeline:** Pure Python CLI with a clean, neutral intermediate format (`clip_manifest.json`). No bloated web UI, no vendor lock-in.
- **Pennies per episode:** Runs transcription locally (`mlx-whisper` on Apple Silicon or `faster-whisper` on CPU) and pairs with ultra-cheap, swappable LLMs (defaults to `glm-5.3-flash` on Ollama Cloud, or switch to Gemini 2.5 Flash / OpenAI in one line).
- **Zero-server automation:** Backfill 100+ old episodes locally on your Mac, then let **GitHub Actions** process every new RSS episode automatically via webhook (`repository_dispatch` from n8n, Make, or Zapier).
- **Never bloats your Git repo:** Full audio/video files are downloaded temporarily, processed, and deleted automatically (and blocked by `.gitignore`).

---

## Key Features

- **Any Input Source:** RSS feeds (`<enclosure>` with automatic GUID deduplication), local audio (`.mp3`, `.wav`, `.m4a`), local video (`.mp4`, `.mov`, `.mkv`), or YouTube URLs via optional `yt-dlp`.
- **Smart Energy Pre-Filtering:** Detects local audio energy and laughter bursts before calling an LLM, cutting token usage and focusing on high-engagement moments.
- **Viral Scoring + Cold-Open Mode:** Scores candidate clips, writes titles and social copy, and automatically suggests a punchy **2–4 second Cold-Open hook** from elsewhere in the episode when a great moment starts slowly.
- **Word-Level Captions & Visual Cues:** Generates tight word-chunked captions (`.srt` + `.json`) and structured `visual_cues` (`punch_zoom`, `callout_card`, `broll_query`) so downstream 9:16 video renderers can add zooms, callouts, and B-roll deterministically.
- **Real Speaker vs. Character Awareness:** Works effortlessly for both **Talk / Interview Podcasts** (`--podcast-mode talk`) and **Roleplay / Fiction / Actual-Play Shows** (`--podcast-mode roleplay`), decoupling the human voice in your Voice-DB (~2 KB JSON embedding per speaker, no audio stored) from the character they play in a given season or episode.
- **Human-in-the-Loop Review Without a Frontend:** Approve clips, tweak titles, or override speaker/character assignments in **Google Sheets** or a **local CSV**.
- **Pluggable Exporters & Webhooks:** Export clean per-line PCM16 WAV dialogue stems, 9:16 video clip render plans + captions, and fire optional webhooks straight into **n8n**, **Metricool**, or your own publishing workflow.

---

## How It Works

```text
RSS Feed / MP3 / MP4 / YouTube
  └─> Ingest & Audio Extraction (ffmpeg, temp download + auto-cleanup)
        └─> Optional Local Pre-Filter (audio energy & laughter peaks)
        └─> Word-Level Transcription (mlx-whisper on Mac | faster-whisper on CPU)
        └─> Stage 1: Voice-DB Matching (~2 KB speaker embeddings, guest sample extraction)
        └─> Stage 2: Swappable LLM (viral clip scoring, Cold-Open hooks, visual_cues, optional role tagging)
              └─> clip_manifest.json (neutral, schema-clean intermediate format)
                    ├─> Review & Approve: Google Sheets (optional) OR Local CSV
                    └─> Pluggable Exporters + Optional Webhook (n8n / Metricool)
                          ├─> 9:16 Video Clip Plan + Word-Chunk Captions (SRT/JSON) + visual_cues
                          └─> Clean Per-Line WAV Audio Stems + Structured Production JSON
```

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

> Want to use **Gemini 2.5 Flash**, **OpenAI**, or a **local Ollama** instance? Just swap `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` — no code changes required.

### 3. Analyze an Episode (or Backfill an RSS Feed)

```bash
# Talk / interview podcast (speakers are themselves — no roleplay/OOC filtering)
podclip analyze \
  --input ./episode_012.mp4 \
  --podcast-mode talk \
  --out ./manifests/ep012.json

# Backfill your latest 10 episodes from an RSS feed (with optional local audio cache)
podclip backfill \
  --rss https://example.com/podcast/feed.xml \
  --podcast-mode talk \
  --out-dir ./manifests \
  --cache-dir ./cache \
  --limit 10
```

### 4. Review & Approve Clips (Local CSV or Google Sheets)

**Option A — Zero-Setup Local CSV Review:**

```bash
# Export candidates to a spreadsheet-friendly CSV
podclip sheet export-csv --manifest ./manifests/ep012.json --csv ./review/ep012.csv

# Mark keepers as "Go" (or "approved") in your spreadsheet editor, then import back:
podclip sheet import-csv --manifest ./manifests/ep012.json --csv ./review/ep012.csv
```

**Option B — Google Sheets Sync:**

Set `GOOGLE_SHEET_ID` and `GOOGLE_SERVICE_ACCOUNT_JSON` in `.env`, then run:

```bash
podclip sheet sync --manifest ./manifests/ep012.json --direction push
podclip sheet sync --manifest ./manifests/ep012.json --direction pull
```

### 5. Export Clips & Captions

```bash
# Export 9:16 video clip plan, word-chunk SRT/JSON captions, visual_cues, and metadata.json
podclip export \
  --manifest ./manifests/ep012.json \
  --media ./episode_012.mp4 \
  --mode video_clip \
  --out ./out/ep012_clips
```

Need to trigger downstream publishing? Set `WEBHOOK_URL` in `.env` and Podclip will POST the exported clip metadata directly to **n8n**, **Metricool**, or any custom webhook.

---

## Talk Podcasts vs. Roleplay & Fiction Shows

Podclip supports two modes out of the box:

- **`--podcast-mode talk`:** Built for interviews, founder chats, comedy banter, and video podcasts. `character` automatically equals `speaker_name`, no lines are filtered out, and LLM calls focus 100% on viral clips, Cold-Open hooks, and `visual_cues`.
- **`--podcast-mode roleplay`:** Built for actual-play RPGs, audio dramas, and fiction podcasts. Real human speakers are enrolled **once** in the Voice-DB and can play **different characters** across seasons or even switch roles mid-episode — while out-of-character (OOC) table talk can be cleanly filtered out.

```bash
# Enroll a real speaker once (stores a ~2 KB embedding JSON, never raw audio)
podclip voice enroll \
  --speaker-id alex \
  --speaker-name "Alex" \
  --campaign season-1 \
  --character "Captain Vex" \
  --audio ./samples/alex.wav

# Bind the same real speaker to a new character for Season 2 (no new audio needed)
podclip voice bind --speaker-id alex --campaign season-2 --character "Dr. Kael"

# Override a character for a single special episode
podclip analyze \
  --input ./special_ep.mp3 \
  --campaign season-1 \
  --cast-override alex="Guest Villain" \
  --out ./manifests/special.json
```

### Series & Character Bible Repository (`--series-repo`)

For recurring fiction or roleplay shows, pass `--series-repo <path>` (or set `PODCLIP_SERIES_REPO`) to load your show's character bible, species/appearance notes, aliases, outfits, and existing asset library (rigs, backgrounds, props) directly from a local repository. Podclip injects this canon into LLM prompts, normalizes model output against your registered cast, and marks already-existing library assets for reuse.

---

## Transcription Backends (`auto` | `mlx` | `faster-whisper` | `mock`)

Podclip supports multiple Whisper transcription backends via `--backend` or `PODCLIP_TRANSCRIBE_BACKEND`:

### 1. `auto` (Default)
Automatically selects the best available backend:
- On **Apple Silicon macOS** (arm64 Darwin): Uses `mlx-whisper` if installed, with GPU acceleration
- On **Linux/CPU** or if `mlx-whisper` is not installed: Falls back to `faster-whisper`

### 2. `mlx` (Apple Silicon GPU Acceleration)
Fast transcription using Apple's MLX framework on M1/M2/M3/M4 Macs:

```bash
# Install MLX backend
pip install 'podclip[mlx]'

# Explicitly use MLX
podclip analyze --input ./episode.mp3 --out ./manifest.json --backend mlx

# Or via environment variable
PODCLIP_TRANSCRIBE_BACKEND=mlx podclip analyze ...
```

The default model `large-v3-turbo` maps to `mlx-community/whisper-large-v3-turbo` on HuggingFace. You can specify any HuggingFace MLX model directly with `--model mlx-community/whisper-large-v3`.

### 3. `faster-whisper` (CPU/CUDA)
Cross-platform backend using CTranslate2, works on Linux, Windows, and macOS:

```bash
# Install faster-whisper backend
pip install 'podclip[whisper]'

# Explicitly use faster-whisper
podclip analyze --input ./episode.mp3 --out ./manifest.json --backend faster-whisper
```

### 4. `mock` (Testing & Development)
Deterministic synthetic transcript for offline testing and development without Whisper:

```bash
podclip analyze --input ./episode.mp3 --out ./manifest.json --backend mock
```

### Configure via YAML

```yaml
# config.yaml
transcribe:
  backend: auto  # auto | mlx | faster-whisper | mock
  model: large-v3-turbo  # or full HuggingFace path
  language: de
```

---

## LLM Execution Modes (`api` | `agent` | `cli`)

Podclip supports three ways to run LLM steps (clip scoring, role tagging, and scene-context extraction) via `--llm-mode` or `PODCLIP_LLM_MODE`:

### 1. `api` (Default)
Calls any OpenAI-compatible endpoint (Ollama Cloud, Gemini OpenAI endpoint, OpenAI, local Ollama) or native Gemini API using `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`.

### 2. `cli` (Local CLI Subprocess — No API Key Required)
Delegates LLM calls to a locally installed CLI tool such as the Gemini CLI. Supports `{model}` and `{prompt_file}` placeholders (when `{prompt_file}` is omitted, prompts are passed via `stdin`):

```bash
podclip analyze \
  --input ./episode_012.mp3 \
  --llm-mode cli \
  --llm-cli-cmd "gemini -m {model}" \
  --model gemini-2.5-flash \
  --out ./manifests/ep012.json
```

Or configure via environment variables: `PODCLIP_LLM_MODE=cli` and `PODCLIP_LLM_CLI_CMD="gemini -m {model}"`.

### 3. `agent` (IDE Agent Handoff — No API Key Required)
Designed for IDE and coding agents (such as **Antigravity**, **Cursor**, or **Claude Code**) using your existing agent subscription:

1. Run `podclip analyze`, `podclip backfill`, or `podclip enrich-scenes` with `--llm-mode agent` (and optional `--agent-dir ./agent_tasks`).
2. Podclip runs all deterministic steps locally (ingest, pre-filter, Whisper transcription, Voice-DB matching), writes all pending LLM prompt files to `<agent_dir>/prompts/<task_id>.json` plus `AGENT_INSTRUCTIONS.md`, and exits cleanly with status code `2`.
3. Your IDE agent reads the prompts, writes valid JSON answers into `<agent_dir>/responses/<task_id>.json`, and can validate them with:
   ```bash
   podclip agent-status ./agent_tasks
   ```
4. Re-run the exact same `podclip` command — Podclip loads the completed responses, enforces series-repo canon, and finishes `clip_manifest.json`.

---

## Automate New Episodes with GitHub Actions + n8n

Podclip ships with a ready-to-use workflow at `.github/workflows/podclip.yml` that runs on `repository_dispatch` (`types: [new-episode]`) or manual `workflow_dispatch`.

When your n8n RSS trigger sees a new episode, send a `POST` request to GitHub:

```http
POST https://api.github.com/repos/<owner>/<repo>/dispatches
Authorization: Bearer <GITHUB_PAT>
Accept: application/vnd.github+json
```

```json
{
  "event_type": "new-episode",
  "client_payload": {
    "rss_url": "https://example.com/podcast/feed.xml",
    "episode_url": "https://cdn.example.com/episodes/ep-105.mp3",
    "episode_id": "ep_105",
    "title": "Episode 105 - Why Bootstrapping Beats Fundraising"
  }
}
```

### Repository Secrets

| Secret | Required | Purpose |
| --- | --- | --- |
| `LLM_API_KEY` | Yes | API key for your LLM provider |
| `LLM_BASE_URL` | No | OpenAI-compatible base URL (default: `https://ollama.com/v1`) |
| `LLM_MODEL` | No | Model name (default: `glm-5.3-flash`) |
| `GOOGLE_SHEET_ID` | No | Target Google Sheet ID for clip review |
| `GOOGLE_SERVICE_ACCOUNT_JSON` | No | Service account credentials for Google Sheets |
| `WEBHOOK_URL` | No | n8n / Metricool webhook for exported clips |

---

## The Neutral `clip_manifest.json` Format

Everything in Podclip flows through `clip_manifest.json`, making it easy to inspect, version, or connect to your own video/audio renderers:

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
      "lines": [
        {
          "line_id": "clip_001_L001",
          "speaker_id": "alex",
          "speaker_name": "Alex",
          "character": "Alex",
          "text": "Never give the first number.",
          "start": 412.0,
          "end": 414.2,
          "words": [
            { "word": "Never", "start": 412.0, "end": 412.4 }
          ]
        }
      ],
      "visual_cues": [
        { "start": 412.0, "end": 414.2, "type": "punch_zoom", "intensity": 0.12 },
        { "start": 413.0, "end": 414.2, "type": "callout_card", "text": "Rule #1" }
      ]
    }
  ]
}
```

---

## CLI Reference

| Command | Description |
| --- | --- |
| `podclip analyze` | Analyze a single audio/video file, URL, or RSS episode into `clip_manifest.json` |
| `podclip backfill` | Batch-process an RSS feed locally with GUID deduplication and optional audio cache |
| `podclip enrich-scenes` | Extract visual scene context into `clip_manifest.json` from a full transcript |
| `podclip agent-status` | Inspect pending, completed, and invalid JSON tasks in an `--llm-mode agent` directory |
| `podclip voice enroll` | Enroll a real speaker into the lightweight Voice-DB (~2 KB JSON embedding) |
| `podclip voice bind` | Map an enrolled speaker to a character for a specific campaign or season |
| `podclip voice list` | List all enrolled speakers and their campaign bindings |
| `podclip sheet export-csv` | Export clip candidates to a local review CSV |
| `podclip sheet import-csv` | Import `Go`/`approved` decisions and character overrides from a local CSV |
| `podclip sheet sync` | Push candidates or pull approvals from Google Sheets |
| `podclip export` | Run a pluggable exporter (`video_clip` or audio stem/plan export) + optional webhook |

---

## Fast Mode / High-Throughput Batch Processing

For processing large podcast archives (e.g., 232 German YouTube episodes of ~80 min each), Podclip includes optimizations that can achieve **~20–30 seconds per episode** on Apple Silicon Macs (M4 Pro recommended):

### Key Optimizations

1. **YouTube Transcript Fast-Path** (`--transcript-source auto|youtube|whisper`)
   - Fetches existing YouTube subtitles (manual or auto-generated) for clip discovery in ~1-2 seconds
   - Runs Whisper only on selected clips (3-5 per episode) for accurate word-level timestamps
   - Falls back to full Whisper when no subtitles are available

2. **Clip-Only Video Downloads** (`--fast-youtube`)
   - Downloads only the needed 30-90s clip sections (plus padding) via `yt-dlp --download-sections`
   - Avoids downloading full 80-minute video files
   - Automatic fallback to full download if section download fails

3. **Apple Silicon Hardware Encoding** (`--video-encoder auto|videotoolbox|libx264`)
   - Detects `h264_videotoolbox` on Apple Silicon and uses GPU-accelerated encoding
   - Parallel clip rendering with `--render-workers` (auto-detects optimal count)
   - Falls back cleanly to `libx264` on Linux or when unavailable

4. **Faster Framing Modes** (`--crop-mode active_speaker|center|left|right|custom`)
   - Fixed-camera podcast seasons can skip face detection entirely with preset crops
   - `--frame-stride N` samples every Nth frame for faster active-speaker detection
   - Downscaled detection and temporal smoothing reduce processing time

5. **Staged Parallel Pipeline** (`--discovery-workers`, `--download-workers`, `--render-workers`)
   - Overlaps stages: while episode N is downloading, N+1..N+k are running LLM clip discovery
   - Conservative download concurrency (default 2) to avoid YouTube rate limits
   - Preserves resume state, per-episode error isolation, and `--cleanup-after` behavior

### Recommended Apple Silicon M4 Pro Usage

```bash
# Fast batch processing of a YouTube playlist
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

# Or for maximum speed on fixed-camera podcasts:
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

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

Pull requests for new exporters (e.g. FFmpeg/Remotion 9:16 renderers, DaVinci Resolve timelines, or additional transcription backends) are welcome.
