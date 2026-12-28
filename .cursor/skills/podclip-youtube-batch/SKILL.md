---
name: podclip-youtube-batch
description: Batch-process a YouTube podcast playlist or RSS feed with podclip. Use when processing multiple episodes from a podcast series.
---

# Batch Processing Podcasts with Podclip

This skill guides you through batch-processing multiple podcast episodes — either from an RSS feed (native support) or YouTube playlist (via scripting).

## Method 1: RSS Feed Backfill (Recommended)

Podclip has native RSS batch support with GUID deduplication.

### Basic Backfill

```bash
podclip backfill \
  --rss https://example.com/podcast/feed.xml \
  --podcast-mode talk \
  --out-dir ./manifests \
  --cache-dir ./audio_cache
```

### Options for Large Backfills

```bash
podclip backfill \
  --rss https://example.com/podcast/feed.xml \
  --podcast-mode talk \
  --out-dir ./manifests \
  --cache-dir ./audio_cache \
  --state-file ./backfill_state.json \
  --limit 10 \
  --backend mlx
```

| Flag | Purpose |
|------|---------|
| `--state-file` | Tracks processed GUIDs to avoid reprocessing |
| `--limit N` | Process at most N new episodes per run |
| `--force` | Reprocess already-seen GUIDs |
| `--cache-dir` | Cache downloaded audio locally |

### Resume After Interruption

The state file tracks progress. Simply re-run the same command:

```bash
# First run: processes episodes 1-10
podclip backfill --rss ... --limit 10 --state-file ./state.json

# Second run: automatically skips 1-10, processes 11-20
podclip backfill --rss ... --limit 10 --state-file ./state.json
```

## Method 2: YouTube Playlist Processing

Podclip processes individual YouTube URLs. For playlists, extract URLs first with `yt-dlp`.

### Step 1: Extract Playlist URLs

```bash
# Install yt-dlp if needed
pip install yt-dlp

# Extract all video URLs from playlist (no download)
yt-dlp --flat-playlist --print url \
  "https://youtube.com/playlist?list=PLAYLIST_ID" \
  > youtube_urls.txt

# Preview
head youtube_urls.txt
wc -l youtube_urls.txt
```

### Step 2: Process Episodes Sequentially

Create a processing script:

```bash
#!/bin/bash
# process_youtube_batch.sh

URLS_FILE="youtube_urls.txt"
OUT_DIR="./manifests"
CACHE_DIR="./cache"
STATE_FILE=".youtube_batch_state"

mkdir -p "$OUT_DIR" "$CACHE_DIR"

# Track processed URLs
touch "$STATE_FILE"

while IFS= read -r url; do
    # Skip empty lines
    [[ -z "$url" ]] && continue
    
    # Skip already processed
    if grep -qF "$url" "$STATE_FILE"; then
        echo "SKIP: $url (already processed)"
        continue
    fi
    
    # Extract video ID for filename
    VIDEO_ID=$(echo "$url" | grep -oP '(?<=v=)[^&]+' || echo "$url" | grep -oP '[^/]+$')
    
    echo "Processing: $VIDEO_ID"
    
    # Analyze with podclip
    if podclip analyze \
        --input "$url" \
        --podcast-mode talk \
        --cache-dir "$CACHE_DIR" \
        --out "$OUT_DIR/${VIDEO_ID}.json"; then
        
        # Mark as processed
        echo "$url" >> "$STATE_FILE"
        echo "SUCCESS: $VIDEO_ID"
    else
        echo "FAILED: $VIDEO_ID"
    fi
    
    # Rate limiting: wait between downloads to avoid YouTube throttling
    sleep 10
done < "$URLS_FILE"
```

Run it:
```bash
chmod +x process_youtube_batch.sh
./process_youtube_batch.sh
```

### Step 3: Conservative Rate Limiting

YouTube may throttle or block aggressive downloads. Best practices:

```bash
# In your batch script, add delays:
sleep 10  # 10 seconds between episodes

# Or use yt-dlp rate limiting:
# In config.yaml or yt-dlp config:
# --sleep-interval 5 --max-sleep-interval 15
```

If you get 403/429 errors:
1. Increase sleep intervals (30-60 seconds)
2. Use a different IP/VPN
3. Process in smaller batches across days

## Step 4: Batch Export

After analysis, export all clips:

### Export All Manifests

```bash
# Export each manifest's clips
for manifest in ./manifests/*.json; do
    episode_id=$(basename "$manifest" .json)
    
    # Find corresponding media (if cached)
    media=$(find ./cache -name "*${episode_id}*" -type f | head -1)
    
    if [[ -f "$media" ]]; then
        podclip export \
            --manifest "$manifest" \
            --media "$media" \
            --mode video_clip \
            --render \
            --only-approved \
            --max-clips 5 \
            --out "./clips/${episode_id}"
    else
        echo "WARN: No media found for $episode_id (plan-only export)"
        podclip export \
            --manifest "$manifest" \
            --mode video_clip \
            --out "./clips/${episode_id}"
    fi
done
```

### Top Clips Across All Episodes

```bash
# Find top 20 clips across all episodes
python3 << 'EOF'
import json
from pathlib import Path

clips = []
for mf in Path("./manifests").glob("*.json"):
    with open(mf) as f:
        m = json.load(f)
    for c in m.get("clips", []):
        clips.append({
            "file": mf.name,
            "clip_id": c["clip_id"],
            "score": c["score"],
            "title": c["title"]
        })

for c in sorted(clips, key=lambda x: x["score"], reverse=True)[:20]:
    print(f"{c['score']:.1f} | {c['file']} | {c['title'][:50]}")
EOF
```

## Parallel Processing (Advanced)

For faster batch processing with multiple cores:

```bash
# Using GNU parallel (install: brew install parallel / apt install parallel)
cat youtube_urls.txt | parallel -j 2 --delay 15 '
    VIDEO_ID=$(echo {} | grep -oP "(?<=v=)[^&]+" || basename {})
    podclip analyze \
        --input {} \
        --podcast-mode talk \
        --out ./manifests/${VIDEO_ID}.json \
        2>&1 | tee ./logs/${VIDEO_ID}.log
'
```

**Warning:** Parallel YouTube downloads increase ban risk. Use `-j 2` max with 15+ second delays.

## Cleanup After Batch

Remove temporary media files to save disk space:

```bash
# If using --cache-dir, media is preserved
# Otherwise, podclip auto-cleans temp files

# To manually clean cache:
rm -rf ./cache/*.mp3 ./cache/*.m4a ./cache/*.mp4

# Keep manifests and exported clips
```

## Monitoring Progress

### Check Batch Status

```bash
# Count processed vs total
echo "Processed: $(wc -l < .youtube_batch_state) / $(wc -l < youtube_urls.txt)"

# List failed (not in state file)
comm -23 <(sort youtube_urls.txt) <(sort .youtube_batch_state) | head
```

### Aggregate Statistics

```bash
python3 << 'EOF'
import json
from pathlib import Path

total_clips = 0
total_duration = 0
high_score = 0

for mf in Path("./manifests").glob("*.json"):
    with open(mf) as f:
        m = json.load(f)
    total_clips += len(m.get("clips", []))
    total_duration += m.get("source", {}).get("duration", 0)
    high_score += sum(1 for c in m.get("clips", []) if c.get("score", 0) >= 7)

print(f"Episodes: {len(list(Path('./manifests').glob('*.json')))}")
print(f"Total clips: {total_clips}")
print(f"High-score clips (≥7): {high_score}")
print(f"Total duration: {total_duration/3600:.1f} hours")
EOF
```

## Troubleshooting

### "HTTP Error 429: Too Many Requests"

YouTube rate limiting. Solutions:
- Increase `sleep` between downloads (30-60s)
- Spread processing across multiple days
- Use a VPN or different IP

### "Video unavailable"

Some playlist videos may be:
- Region-locked
- Age-restricted
- Deleted/private

Skip them in your batch script:
```bash
if ! podclip analyze --input "$url" ...; then
    echo "$url" >> failed_urls.txt
    continue
fi
```

### "Out of disk space"

Use `--cache-dir` and clean between batches:
```bash
# After exporting clips from each episode
rm -f "$CACHE_DIR"/*.mp4 "$CACHE_DIR"/*.m4a
```

### "LLM API rate limit"

For large batches, stagger LLM calls:
```yaml
# In config.yaml:
llm:
  timeout_seconds: 300
```

Or switch to `--llm-mode agent` for async processing with IDE agents.
