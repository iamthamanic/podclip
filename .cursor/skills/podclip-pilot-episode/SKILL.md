---
name: podclip-pilot-episode
description: Run and evaluate a single pilot episode through podclip. Use when testing podclip on a new podcast, tuning settings, or analyzing one specific episode.
---

# Pilot Episode Analysis with Podclip

This skill guides you through analyzing a single podcast episode to test and tune podclip settings before batch processing.

## Prerequisites Check

Before running analysis, verify the environment:

```bash
# Check Python and ffmpeg
python3 --version  # Requires 3.10+
ffmpeg -version

# Check podclip is installed
podclip --help

# For Apple Silicon: verify mlx-whisper
python3 -c "import mlx_whisper; print('MLX ready')" 2>/dev/null || echo "mlx-whisper not installed"

# For Linux/CPU: verify faster-whisper
python3 -c "import faster_whisper; print('faster-whisper ready')" 2>/dev/null || echo "faster-whisper not installed"

# For video active-speaker detection (optional)
python3 -c "import cv2, mediapipe; print('Video detection ready')" 2>/dev/null || echo "OpenCV/MediaPipe not installed"
```

## Step 1: Configure LLM

Set LLM credentials in `.env` or environment:

```bash
export LLM_BASE_URL=https://ollama.com/v1
export LLM_API_KEY=your-key
export LLM_MODEL=glm-5.3-flash

# Or for Gemini:
# export LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
# export LLM_API_KEY=your-gemini-key
# export LLM_MODEL=gemini-2.5-flash
```

## Step 2: Choose Input Source

Podclip accepts multiple input types:

```bash
# Local video file
podclip analyze --input ./episode.mp4 ...

# Local audio file
podclip analyze --input ./episode.mp3 ...

# YouTube URL (requires pip install 'podclip[yt]')
podclip analyze --input "https://youtube.com/watch?v=XXXXX" ...

# HTTP URL
podclip analyze --input "https://cdn.example.com/episode.mp3" ...

# Latest from RSS feed
podclip analyze --rss https://example.com/feed.xml --latest ...
```

## Step 3: Run Pilot Analysis

### For Talk/Interview Podcasts

```bash
podclip analyze \
  --input ./pilot_episode.mp4 \
  --podcast-mode talk \
  --out ./manifests/pilot.json
```

### For Roleplay/Fiction Podcasts

```bash
podclip analyze \
  --input ./pilot_episode.mp4 \
  --podcast-mode roleplay \
  --campaign season-1 \
  --out ./manifests/pilot.json
```

### With Custom Settings

```bash
podclip analyze \
  --input ./pilot_episode.mp4 \
  --podcast-mode talk \
  --backend mlx \
  --model gemini-2.5-flash \
  --cache-dir ./cache \
  --samples-dir ./unknown_speakers \
  --out ./manifests/pilot.json
```

## Step 4: Inspect Results

After analysis, examine the manifest:

```bash
# View clip count and scores
cat ./manifests/pilot.json | python3 -c "
import json, sys
m = json.load(sys.stdin)
print(f'Total clips: {len(m[\"clips\"])}')
for c in sorted(m['clips'], key=lambda x: x['score'], reverse=True)[:10]:
    print(f\"  {c['score']:.1f} | {c['title'][:50]}...\")
"

# Check metadata
cat ./manifests/pilot.json | python3 -c "
import json, sys
m = json.load(sys.stdin)
print(f'Backend: {m[\"metadata\"].get(\"transcribe_backend\")}')
print(f'Energy windows: {m[\"metadata\"].get(\"energy_windows_detected\")}')
print(f'Scene contexts: {m[\"metadata\"].get(\"scene_context_enriched\")}')
"
```

### Quality Indicators

| Metric | Good Range | Action if Low |
|--------|------------|---------------|
| Clips found | 15–40 per 2h episode | Check transcript quality, reduce chunk_max_chars |
| High-score clips (≥7) | 5–15 | Adjust LLM model or prompt temperature |
| Cold-opens suggested | 3–8 | Normal — not all clips need hooks |
| Energy windows | 10–30 | Lower prefilter.min_score threshold |

## Step 5: Export Test Clip

Render a single top clip to verify quality:

```bash
# Export only the top clip with video rendering
podclip export \
  --manifest ./manifests/pilot.json \
  --media ./pilot_episode.mp4 \
  --mode video_clip \
  --render \
  --max-clips 1 \
  --out ./test_clips
```

### Inspect Exported Artifacts

```bash
ls -la ./test_clips/*/
# Should contain:
# - video_clip_plan.json
# - captions.srt / captions.json / captions.ass
# - metadata.json
# - {slug}.mp4 (if --render was used)
```

### Check Active Speaker Detection

If video rendering used active-speaker detection:

```bash
cat ./test_clips/*/video_clip_plan.json | python3 -c "
import json, sys
p = json.load(sys.stdin)
asd = p.get('active_speaker') or {}
print(f'Render kind: {p.get(\"render_kind\")}')
print(f'Scene cuts: {len(asd.get(\"scene_cuts\", []))}')
print(f'Crop intervals: {len(asd.get(\"crop_intervals\", []))}')
print(f'Detector: {asd.get(\"detector_backend\", \"N/A\")}')
"
```

## Step 6: Tune Settings

Based on pilot results, adjust `config.yaml`:

### If too few clips found:
```yaml
llm:
  chunk_max_chars: 12000  # Larger context windows
prefilter:
  min_score: 0.45  # Lower energy threshold
```

### If clips miss good moments:
```yaml
llm:
  chunk_overlap_segments: 8  # More overlap between chunks
  temperature: 0.3  # Slightly more creative
```

### If active-speaker switching too fast:
```yaml
video_clip:
  min_hold_seconds: 2.5  # Longer minimum hold
  switch_hysteresis: 1.4  # Higher bar for switching
```

## Step 7: Approve Clips for Export

Before batch exporting, review and approve clips:

```bash
# Export to CSV for review
podclip sheet export-csv \
  --manifest ./manifests/pilot.json \
  --csv ./review/pilot.csv

# Edit CSV: set "status" column to "approved" for keepers

# Import decisions back
podclip sheet import-csv \
  --manifest ./manifests/pilot.json \
  --csv ./review/pilot.csv

# Export only approved clips
podclip export \
  --manifest ./manifests/pilot.json \
  --media ./pilot_episode.mp4 \
  --mode video_clip \
  --render \
  --only-approved \
  --out ./final_clips
```

## Troubleshooting

### "No transcription backend installed"
```bash
# Apple Silicon:
pip install 'podclip[mlx]'

# Linux/CPU:
pip install 'podclip[whisper]'
```

### "yt-dlp is not installed"
```bash
pip install 'podclip[yt]'
```

### "OpenCV not installed; falling back to center-crop"
```bash
pip install opencv-python-headless mediapipe
```

### LLM timeout errors
```yaml
# In config.yaml:
llm:
  timeout_seconds: 300  # Increase from default 180
```

### Low-quality transcripts
```yaml
# In config.yaml:
transcribe:
  model: "large-v3"  # Use full model instead of turbo
```
