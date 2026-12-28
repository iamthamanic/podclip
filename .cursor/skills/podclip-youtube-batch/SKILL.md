---
name: podclip-youtube-batch
description: Batch-process a YouTube podcast playlist or RSS feed with podclip using the youtube-batch command and fast-mode optimizations. Use when processing multiple episodes from a podcast series.
---

# Batch Processing YouTube Playlists with Podclip

This skill guides you through batch-processing multiple podcast episodes from YouTube playlists using podclip's high-throughput fast mode.

## Prerequisites Check

```bash
# Check Python and ffmpeg
python3 --version  # Requires 3.10+
ffmpeg -version

# Check podclip is installed with YouTube support
podclip --help
python3 -c "import yt_dlp; print('yt-dlp ready')" 2>/dev/null || pip install 'podclip[yt]'

# For Apple Silicon hardware encoding
ffmpeg -encoders | grep videotoolbox
```

## Method 1: YouTube Playlist Batch (Recommended)

Podclip has a dedicated `youtube-batch` command with built-in fast-mode optimizations.

### Basic Playlist Processing

```bash
podclip youtube-batch \
  --playlist "https://www.youtube.com/playlist?list=YOUR_PLAYLIST_ID" \
  --out-dir ./output \
  --podcast-mode talk
```

### Fast Mode (Apple Silicon M4 Pro)

For maximum throughput (~20-30 sec/episode):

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

### Key Fast Mode Flags

| Flag | Purpose | Recommendation |
|------|---------|----------------|
| `--fast-youtube` | Enable YouTube transcript fast-path + clip-only downloads | Always use for speed |
| `--transcript-source youtube` | Use existing YouTube subtitles for clip discovery | Faster than Whisper |
| `--youtube-video` | Download video (not just audio) | Required for --render |
| `--youtube-resolution 720` | Download 720p video | Balance of speed/quality |
| `--video-encoder auto` | Auto-detect h264_videotoolbox on Apple Silicon | Use GPU encoding |
| `--crop-mode center` | Fixed center crop (skip face detection) | Faster for single-camera |
| `--frame-stride 5` | Sample every 5th frame for face detection | Faster active speaker |
| `--discovery-workers 4` | Parallel LLM clip discovery | Tune to CPU cores |
| `--download-workers 2` | Parallel downloads | Keep low to avoid YouTube limits |
| `--render-workers 4` | Parallel video rendering | Tune to CPU cores |
| `--cleanup-after` | Delete downloaded media after processing | Save disk space |

### Maximum Speed (Fixed-Camera Podcasts)

For podcasts with a single fixed camera angle:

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

## Method 2: RSS Feed Backfill

For podcasts with RSS feeds:

```bash
podclip backfill \
  --rss https://example.com/podcast/feed.xml \
  --out-dir ./manifests \
  --cache-dir ./audio_cache \
  --state-file ./backfill_state.json \
  --limit 20 \
  --podcast-mode talk
```

| Flag | Purpose |
|------|---------|
| `--state-file` | Tracks processed GUIDs to avoid reprocessing |
| `--limit N` | Process at most N new episodes per run |
| `--force` | Reprocess already-seen GUIDs |
| `--cache-dir` | Cache downloaded audio locally |

### Resume After Interruption

The state file tracks progress:

```bash
# First run: processes episodes 1-20
podclip backfill --rss ... --limit 20 --state-file ./state.json

# Second run: automatically skips 1-20, processes 21-40
podclip backfill --rss ... --limit 20 --state-file ./state.json
```

## Include/Exclude Filtering

Filter episodes by title patterns:

```bash
podclip youtube-batch \
  --playlist "..." \
  --include-regex "Episode \d+" \
  --exclude-regex "(Trailer|Teaser|Preview)" \
  --out-dir ./output
```

## Performance Expectations

| Hardware | Mode | Throughput |
|----------|------|------------|
| M4 Pro (14-core) | Full pipeline with `--fast-youtube` | ~20-30 sec/episode |
| M4 Pro (14-core) | Discovery only (no render) | ~5-10 sec/episode |
| Linux (8-core) + libx264 | Full pipeline | ~60-90 sec/episode |

## Monitoring Progress

### Check Batch Status

```bash
# Count processed episodes
ls -la ./output/*.json | wc -l

# View latest processing log
tail -f ./output/batch.log
```

### Aggregate Statistics

```bash
python3 << 'EOF'
import json
from pathlib import Path

total_clips = 0
high_score = 0

for mf in Path("./output").glob("**/clip_manifest.json"):
    with open(mf) as f:
        m = json.load(f)
    total_clips += len(m.get("clips", []))
    high_score += sum(1 for c in m.get("clips", []) if c.get("score", 0) >= 7)

print(f"Episodes: {len(list(Path('./output').glob('**/clip_manifest.json')))}")
print(f"Total clips: {total_clips}")
print(f"High-score clips (≥7): {high_score}")
EOF
```

## Batch Export After Processing

Export all clips from processed manifests:

```bash
for manifest in ./output/*/clip_manifest.json; do
    episode_dir=$(dirname "$manifest")
    
    podclip export \
        --manifest "$manifest" \
        --media "$episode_dir/video.mp4" \
        --mode video_clip \
        --render \
        --only-approved \
        --max-clips 5 \
        --out "$episode_dir/clips"
done
```

## Troubleshooting

### "HTTP Error 429: Too Many Requests"

YouTube rate limiting. Solutions:
- Reduce `--download-workers` to 1
- Add longer delays between episodes
- Spread processing across multiple days

### "Video unavailable"

Some playlist videos may be:
- Region-locked
- Age-restricted
- Deleted/private

These are automatically skipped with error logging.

### "h264_videotoolbox not available"

Apple Silicon hardware encoding not detected:
- Verify `ffmpeg -encoders | grep videotoolbox`
- Use `--video-encoder libx264` as fallback

### "Out of disk space"

```bash
# Use --cleanup-after to auto-delete media after processing
podclip youtube-batch --cleanup-after ...

# Or manually clean between batches
rm -rf ./output/*/video.mp4
```

### LLM API Rate Limits

For large batches:
- Reduce `--discovery-workers`
- Increase LLM timeout in config.yaml
- Consider `--llm-mode agent` for async processing
