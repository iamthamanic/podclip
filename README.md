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
| **Any Input Source** | RSS feeds (auto GUID dedup), local audio (`.mp3`, `.wav`, `.m4a`), local video (`.mp4`, `.mov`, `.mkv`), or YouTube URLs via `yt-dlp` |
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
| **3. Transcription** | Word-level timing, segment boundaries | Whisper (mlx/faster-whisper) |
| **4. Speaker Matching** | Map audio to enrolled real speakers | Voice-DB embeddings (deterministic) |
| **5. Role/Character Tagging** | Assign spoken character per line (roleplay mode only) | **LLM** (prompt-based) |
| **6. Clip Discovery** | Find viral moments, score 0–10, suggest Cold-Opens | **LLM** (prompt-based) |
| **7. Visual Cues** | `punch_zoom`, `callout_card`, `broll_query` suggestions | **LLM** (prompt-based) |
| **8. Scene Context** | Extract GM/narrator setting, props, staging (StoryPipe) | **LLM** (prompt-based) |
| **9. Caption Generation** | Word-chunk timing, line wrapping, ASS styling | Python (deterministic) |
| **10. Active Speaker Crop** | 9:16 reframing, shot planning, speaker switching | OpenCV + MediaPipe (deterministic) |
| **11. Video Rendering** | Concat, crop, overlay, burn-in captions | ffmpeg (deterministic) |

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

### Review & Approval Workflow

After analysis, clips are in `candidate` status. Mark them `approved` or `rejected` via:

1. **Local CSV:** `podclip sheet export-csv` → edit in Excel/Numbers → `podclip sheet import-csv`
2. **Google Sheets:** `podclip sheet sync --direction push` → edit in Sheets → `podclip sheet sync --direction pull`

Export only approved clips with `--only-approved`.

---

## Transcription Backends

| Backend | Install | Best For |
|---------|---------|----------|
| `auto` | Detects available | Default — picks `mlx` on Apple Silicon, `faster-whisper` elsewhere |
| `mlx` | `pip install 'podclip[mlx]'` | Apple Silicon Macs (fastest local option) |
| `faster-whisper` | `pip install 'podclip[whisper]'` | Linux, Intel Macs, GitHub Actions |
| `mock` | Built-in | Tests and offline dry-runs (synthetic transcript) |

### Whisper Models

| Model | Speed | Quality | Config |
|-------|-------|---------|--------|
| `large-v3-turbo` | Fast | Excellent | Default |
| `large-v3` | Slower | Highest | For critical accuracy |
| `medium` | Fastest | Good | For quick iteration |

```yaml
transcribe:
  backend: "auto"
  model: "large-v3-turbo"
  language: "de"
```

---

## LLM Execution Modes (`api` | `cli` | `agent`)

### 1. `api` (Default)

Calls any OpenAI-compatible endpoint:

```bash
# Environment variables
export LLM_BASE_URL=https://ollama.com/v1
export LLM_API_KEY=your-key
export LLM_MODEL=glm-5.3-flash

podclip analyze --input ./ep.mp4 --out ./manifest.json
```

**Supported providers:**
- Ollama Cloud (`https://ollama.com/v1`)
- Google Gemini OpenAI endpoint
- OpenAI (`https://api.openai.com/v1`)
- Any OpenAI-compatible API

### 2. `cli` (Local CLI Subprocess)

Delegates LLM calls to a locally installed CLI tool. No API key required if the CLI handles auth.

```bash
podclip analyze \
  --input ./ep.mp4 \
  --llm-mode cli \
  --llm-cli-cmd "gemini -m {model}" \
  --model gemini-2.5-flash \
  --out ./manifest.json
```

The command template supports `{model}` and `{prompt_file}` placeholders:
- `{model}` → replaced with `--model` value
- `{prompt_file}` → replaced with temp file path (or stdin if omitted)

### 3. `agent` (IDE Agent Handoff)

Designed for IDE agents (Cursor, Claude Code, etc.) using your existing agent subscription:

```bash
podclip analyze \
  --input ./ep.mp4 \
  --llm-mode agent \
  --agent-dir ./agent_tasks \
  --out ./manifest.json
```

**Workflow:**
1. Podclip runs all deterministic steps (ingest, transcription, Voice-DB matching)
2. Writes pending LLM prompts to `<agent_dir>/prompts/<task_id>.json` + `AGENT_INSTRUCTIONS.md`
3. Exits with code `2` (tasks pending)
4. Your IDE agent reads prompts, writes JSON responses to `<agent_dir>/responses/<task_id>.json`
5. Re-run the same command — Podclip loads responses and finishes the manifest

Check status anytime:
```bash
podclip agent-status ./agent_tasks
```

---

## Talk Podcasts vs. Roleplay & Fiction Shows

### `--podcast-mode talk` (Default for interviews, talk shows)

- `character` automatically equals `speaker_name`
- No OOC filtering, no role tagging
- LLM focuses 100% on viral clips, Cold-Opens, and visual cues

### `--podcast-mode roleplay` (For DnD, RPGs, fiction podcasts)

- Real speakers can play different characters across episodes
- LLM tags each line with spoken character (Faruk, Gumo, NPC:Innkeeper, Erzähler, OOC)
- OOC (out-of-character) lines can be excluded from exports
- Voice-DB enrollment persists speaker embeddings (~2KB JSON, no audio stored)

```bash
# Enroll a real speaker once
podclip voice enroll \
  --speaker-name "Max" \
  --speaker-id max \
  --campaign season-1 \
  --character "Faruk" \
  --audio ./samples/max_clean.wav

# Bind same speaker to new character for Season 2
podclip voice bind --speaker-id max --campaign season-2 --character "Borum"

# List all enrolled speakers
podclip voice list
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
  min_hold_seconds: 1.8      # Min time before switching speakers
  switch_hysteresis: 1.25    # Challenger must beat current by 25%
```

Disable with `--no-active-speaker` for static center crop.

---

## Review & Approval Workflow

### Option A: Local CSV (Zero Setup)

```bash
# Export candidates to CSV
podclip sheet export-csv --manifest ./manifest.json --csv ./review.csv

# Edit in Excel/Numbers: set "status" column to "approved" or "rejected"
# Optionally override "character" column per line

# Import decisions back
podclip sheet import-csv --manifest ./manifest.json --csv ./review.csv
```

### Option B: Google Sheets

Set environment variables:
```env
GOOGLE_SHEET_ID=your-sheet-id
GOOGLE_SERVICE_ACCOUNT_JSON=path/to/service-account.json
```

```bash
# Push candidates to Sheets
podclip sheet sync --manifest ./manifest.json --direction push

# Edit in Google Sheets...

# Pull approved clips back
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

**Outputs per clip:**
- `video_clip_plan.json` — Full production plan
- `captions.srt` / `captions.json` / `captions.ass` — Word-level captions
- `metadata.json` — Clip metadata for downstream tools
- `{slug}.mp4` — Rendered 9:16 video (if `--render`)

### `storypipe` — Animation Production Assets

```bash
podclip export \
  --manifest ./manifest.json \
  --media ./episode.mp4 \
  --mode storypipe \
  --storypipe-mode cartoon \
  --out ./storypipe_assets
```

**Outputs per clip:**
- Per-line PCM16 48kHz WAV dialogue stems
- StoryPipe v3 production plan JSON
- Scene context with staging, props, performances

---

## GitHub Actions Automation

Podclip ships with `.github/workflows/podclip.yml` for automatic processing of new RSS episodes.

### Trigger via n8n/Make/Zapier

When your RSS trigger sees a new episode, POST to GitHub:

```http
POST https://api.github.com/repos/<owner>/<repo>/dispatches
Authorization: Bearer <GITHUB_PAT>
Content-Type: application/json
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
| `--rss` | analyze, backfill | RSS feed URL |
| `--out` / `--out-dir` | analyze, backfill | Output path |
| `--podcast-mode` | analyze, backfill | `talk` or `roleplay` |
| `--backend` | analyze, backfill | Transcription backend |
| `--model` | analyze, backfill, enrich-scenes | Override LLM model |
| `--llm-mode` | analyze, backfill, enrich-scenes | `api`, `cli`, or `agent` |
| `--campaign` | analyze, backfill | Active campaign ID |
| `--cast-override` | analyze, backfill | Per-episode character override |
| `--no-prefilter` | analyze, backfill | Disable energy pre-filter |
| `--render` | export | Render final MP4 (video_clip mode) |
| `--only-approved` | export | Export only approved clips |
| `--max-clips` | export | Limit to top N clips by score |

---

## Configuration Reference

See `config.example.yaml` for full reference. Key sections:

### `podcast`
```yaml
podcast:
  name: "My Podcast"
  mode: "talk"           # talk | roleplay
  rss_url: ""
  language: "en"
  campaign_id: ""
```

### `llm`
```yaml
llm:
  mode: "api"            # api | cli | agent
  base_url: "https://ollama.com/v1"
  model: "glm-5.3-flash"
  chunk_max_chars: 9000
  chunk_overlap_segments: 6
  temperature: 0.2
  timeout_seconds: 180
```

### `transcribe`
```yaml
transcribe:
  backend: "auto"        # auto | mlx | faster-whisper | mock
  model: "large-v3-turbo"
  language: "de"
```

### `prefilter`
```yaml
prefilter:
  enabled: true
  window_seconds: 20.0
  step_seconds: 5.0
  min_score: 0.55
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
  word_highlight: true
  show_hook_caption: true
  hook_duration_seconds: 3.6
```

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `LLM_BASE_URL` | OpenAI-compatible API base URL |
| `LLM_API_KEY` | LLM API key |
| `LLM_MODEL` | LLM model name |
| `PODCLIP_LLM_MODE` | Default LLM mode |
| `PODCLIP_LLM_CLI_CMD` | CLI command template |
| `PODCLIP_TRANSCRIBE_BACKEND` | Transcription backend |
| `PODCLIP_WHISPER_MODEL` | Whisper model |
| `PODCLIP_LANGUAGE` | Default language |
| `PODCLIP_CACHE_DIR` | Audio cache directory |
| `GOOGLE_SHEET_ID` | Google Sheets ID |
| `GOOGLE_SERVICE_ACCOUNT_JSON` | Google Sheets credentials |
| `WEBHOOK_URL` | Webhook endpoint |

---

## The Neutral `clip_manifest.json` Format

Everything flows through `clip_manifest.json`, making it easy to inspect, version, or connect to custom renderers:

```json
{
  "schema_version": "1.0",
  "campaign_id": "season-1",
  "source": {
    "kind": "video",
    "episode_id": "ep_012",
    "title": "Episode 12",
    "duration": 7234.5
  },
  "clips": [
    {
      "clip_id": "clip_001",
      "status": "approved",
      "score": 9.4,
      "title": "The 10-Second Negotiation Mistake",
      "reason": "Perfect comedic timing with unexpected punchline",
      "cold_open": {
        "start": 1842.1,
        "end": 1845.3,
        "reason": "Strong hook to grab attention"
      },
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

## Development & Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest -v

# Run with coverage
pytest --cov=podclip --cov-report=html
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

---

## Contributing

Pull requests welcome! Especially for:
- New exporters (DaVinci Resolve, Remotion, Kapwing)
- Additional transcription backends
- Language-specific LLM prompt improvements
- Hardware encoding optimizations
