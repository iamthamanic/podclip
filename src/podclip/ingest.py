"""Input abstraction: RSS feeds, local audio/video files, HTTP media URLs, and optional YouTube via yt-dlp.

All remote media is downloaded to a temporary directory (or optional local cache dir) and cleaned up automatically.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

import httpx

from .manifest import MediaSource, SourceKind

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".opus"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}


@dataclass
class RSSEpisode:
    guid: str
    episode_id: str
    title: str
    media_url: str
    published_at: str | None = None
    duration_raw: str | None = None
    feed_url: str | None = None


def slugify_id(text: str, max_len: int = 64) -> str:
    """Create a StoryPipe-safe identifier matching ^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip()).strip("_.-")
    if not cleaned:
        cleaned = "ep"
    if not cleaned[0].isalnum():
        cleaned = "ep_" + cleaned
    return cleaned[:max_len]


def parse_rss_xml(xml_text: str, feed_url: str | None = None) -> list[RSSEpisode]:
    """Parse standard podcast RSS XML (<item> + <enclosure url=...>) into RSSEpisode entries."""
    root = ET.fromstring(xml_text)
    episodes: list[RSSEpisode] = []
    itunes_ns = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"

    for idx, item in enumerate(root.findall(".//item"), start=1):
        enc = item.find("enclosure")
        if enc is None or not enc.attrib.get("url"):
            continue
        media_url = enc.attrib["url"].strip()
        title = (item.findtext("title") or f"Episode {idx}").strip()
        guid = (item.findtext("guid") or media_url).strip()
        pub_date = (item.findtext("pubDate") or "").strip() or None
        dur_raw = (item.findtext(f"{itunes_ns}duration") or "").strip() or None
        short_hash = hashlib.sha1(guid.encode("utf-8")).hexdigest()[:8]
        ep_id = slugify_id(f"{title[:40]}_{short_hash}")
        episodes.append(
            RSSEpisode(
                guid=guid,
                episode_id=ep_id,
                title=title,
                media_url=media_url,
                published_at=pub_date,
                duration_raw=dur_raw,
                feed_url=feed_url,
            )
        )
    return episodes


def fetch_rss_episodes(rss_url: str, timeout_seconds: float = 30.0) -> list[RSSEpisode]:
    """Fetch and parse a podcast RSS feed URL (or local XML file path)."""
    maybe_path = Path(rss_url)
    if maybe_path.is_file():
        return parse_rss_xml(maybe_path.read_text(encoding="utf-8"), feed_url=str(maybe_path))
    with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
        resp = client.get(rss_url)
        resp.raise_for_status()
        return parse_rss_xml(resp.text, feed_url=rss_url)


class EpisodeStateStore:
    """Tracks processed episode GUIDs for RSS backfill deduplication."""

    def __init__(self, path: str | Path = ".podclip_state.json") -> None:
        self.path = Path(path)
        self._processed: set[str] = set()
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._processed = set(data.get("processed_guids", []))

    def is_processed(self, guid: str) -> bool:
        return guid in self._processed

    def mark_processed(self, guid: str) -> None:
        self._processed.add(guid)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"processed_guids": sorted(self._processed)}, indent=2) + "\n",
            encoding="utf-8",
        )


def is_url(target: str) -> bool:
    parsed = urlparse(target)
    return parsed.scheme in {"http", "https"}


def is_youtube_url(target: str) -> bool:
    parsed = urlparse(target)
    return parsed.scheme in {"http", "https"} and parsed.netloc.lower() in YOUTUBE_HOSTS


def detect_source_kind(target: str, from_rss: bool = False) -> SourceKind:
    if from_rss:
        return "rss"
    if is_youtube_url(target):
        return "youtube"
    suffix = Path(urlparse(target).path if is_url(target) else target).suffix.lower()
    if suffix in VIDEO_EXTS:
        return "video"
    return "audio"


def probe_duration(media_path: Path) -> float:
    """Probe media duration in seconds using ffprobe (falls back to 0.0 if unavailable)."""
    if not shutil.which("ffprobe"):
        return 0.0
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return 0.0
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


def extract_canonical_wav(src: Path, dst: Path, sample_rate: int = 16000) -> Path:
    """Extract PCM16 mono WAV from any audio or video file via ffmpeg."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {proc.stderr.strip()[-400:]}")
    return dst


def _download_http(url: str, dst: Path, timeout_seconds: float = 300.0) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with dst.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1 << 16):
                    fh.write(chunk)
    return dst


def _download_youtube(
    url: str,
    out_dir: Path,
    *,
    video: bool = False,
    resolution: str = "720",
    no_playlist: bool = True,
) -> Path:
    """Download YouTube media via yt-dlp.

    Args:
        url: YouTube video URL.
        out_dir: Directory for downloaded file.
        video: If True, download video (at given resolution); if False, audio-only.
        resolution: Target video height (e.g. "720", "1080"). Ignored if video=False.
        no_playlist: If True, ignore playlist and download only the video at the URL.

    Returns:
        Path to downloaded media file.
    """
    yt_dlp = shutil.which("yt-dlp")
    if not yt_dlp:
        raise RuntimeError("yt-dlp is not installed. Install with: pip install 'podclip[yt]'")

    template = str(out_dir / "yt_media.%(ext)s")

    if video:
        format_spec = f"bestvideo[height<={resolution}]+bestaudio/best[height<={resolution}]/best"
    else:
        format_spec = "bestaudio/best"

    cmd = [yt_dlp, "-f", format_spec, "-o", template]
    if no_playlist:
        cmd.append("--no-playlist")
    cmd.append(url)

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {proc.stderr.strip()[-400:]}")
    matches = sorted(out_dir.glob("yt_media.*"))
    if not matches:
        raise RuntimeError("yt-dlp finished but produced no media file")
    return matches[0]


def download_youtube_sections(
    url: str,
    out_dir: Path,
    sections: list[tuple[float, float]],
    *,
    video: bool = True,
    resolution: str = "720",
    padding_seconds: float = 3.0,
    fallback_to_full: bool = True,
    no_playlist: bool = True,
) -> tuple[Path, list[tuple[float, float]]]:
    """Download only specific time sections of a YouTube video via yt-dlp --download-sections.
    
    Args:
        url: YouTube video URL.
        out_dir: Directory for downloaded file(s).
        sections: List of (start, end) time windows to download.
        video: If True, download video; if False, audio-only.
        resolution: Target video height.
        padding_seconds: Extra padding around each section.
        fallback_to_full: If section download fails, fall back to full video download.
        no_playlist: If True, ignore playlist and download only the video at the URL.
    
    Returns:
        Tuple of (path_to_media, adjusted_sections) where adjusted_sections
        accounts for the padding and actual downloaded content.
    """
    yt_dlp = shutil.which("yt-dlp")
    if not yt_dlp:
        raise RuntimeError("yt-dlp is not installed. Install with: pip install 'podclip[yt]'")
    
    if not sections:
        # No sections specified, download full video
        return _download_youtube(url, out_dir, video=video, resolution=resolution, no_playlist=no_playlist), []
    
    # Merge overlapping sections with padding
    padded = [(max(0.0, s - padding_seconds), e + padding_seconds) for s, e in sections]
    padded.sort(key=lambda x: x[0])
    
    merged: list[tuple[float, float]] = []
    for start, end in padded:
        if merged and start <= merged[-1][1]:
            # Overlapping or adjacent, merge
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    
    # Build --download-sections argument
    # Format: "*start-end" for each section
    section_specs = [f"*{int(s)}-{int(e)}" for s, e in merged]
    section_arg = ",".join(section_specs)
    
    template = str(out_dir / "yt_section.%(ext)s")
    
    if video:
        format_spec = f"bestvideo[height<={resolution}]+bestaudio/best[height<={resolution}]/best"
    else:
        format_spec = "bestaudio/best"
    
    cmd = [
        yt_dlp,
        "-f", format_spec,
        "-o", template,
        "--download-sections", section_arg,
        "--force-keyframes-at-cuts",  # Ensure clean cuts
    ]
    if no_playlist:
        cmd.append("--no-playlist")
    cmd.append(url)
    
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        
        if proc.returncode != 0:
            if fallback_to_full:
                # Fall back to full video download
                return _download_youtube(url, out_dir, video=video, resolution=resolution, no_playlist=no_playlist), sections
            raise RuntimeError(f"yt-dlp section download failed: {proc.stderr.strip()[-400:]}")
        
        # Find downloaded file(s)
        matches = sorted(out_dir.glob("yt_section.*"))
        if not matches:
            if fallback_to_full:
                return _download_youtube(url, out_dir, video=video, resolution=resolution, no_playlist=no_playlist), sections
            raise RuntimeError("yt-dlp finished but produced no media file")
        
        # If multiple sections were downloaded as separate files, we need to concatenate them
        if len(matches) > 1:
            concat_path = out_dir / f"yt_concat{matches[0].suffix}"
            _concat_media_files(matches, concat_path)
            # Clean up individual section files
            for m in matches:
                m.unlink(missing_ok=True)
            return concat_path, merged
        
        return matches[0], merged
        
    except subprocess.TimeoutExpired:
        if fallback_to_full:
            return _download_youtube(url, out_dir, video=video, resolution=resolution, no_playlist=no_playlist), sections
        raise RuntimeError("yt-dlp section download timed out")
    except Exception as e:
        if fallback_to_full:
            return _download_youtube(url, out_dir, video=video, resolution=resolution, no_playlist=no_playlist), sections
        raise e


def _concat_media_files(files: list[Path], output: Path) -> Path:
    """Concatenate multiple media files using ffmpeg concat demuxer."""
    if len(files) == 1:
        shutil.copy2(files[0], output)
        return output
    
    # Create concat list file
    list_path = output.parent / "concat_list.txt"
    with list_path.open("w", encoding="utf-8") as f:
        for p in files:
            # Escape single quotes in path
            escaped = str(p.resolve()).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")
    
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(list_path),
                "-c", "copy",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed: {proc.stderr.strip()[-400:]}")
        return output
    finally:
        list_path.unlink(missing_ok=True)


def compute_section_time_offset(
    original_time: float,
    merged_sections: list[tuple[float, float]],
) -> float:
    """Convert a timestamp from original video time to section-downloaded video time.
    
    When downloading only specific sections, timestamps need to be adjusted
    because the downloaded video starts at 0 for the first section.
    
    Args:
        original_time: Timestamp in original video coordinates.
        merged_sections: List of (start, end) sections that were downloaded.
    
    Returns:
        Adjusted timestamp for the section-downloaded video.
    """
    if not merged_sections:
        return original_time
    
    offset = 0.0
    for section_start, section_end in merged_sections:
        if original_time < section_start:
            # Time is before this section, return current offset
            return offset
        elif original_time <= section_end:
            # Time is within this section
            return offset + (original_time - section_start)
        else:
            # Time is after this section, add section duration to offset
            offset += section_end - section_start
    
    # Time is after all sections
    return offset


def adjust_clip_timestamps_for_sections(
    clips_data: list[dict],
    merged_sections: list[tuple[float, float]],
) -> list[dict]:
    """Adjust clip timestamps when working with section-downloaded video.
    
    This function modifies clip start/end times to work with video that was
    downloaded using --download-sections.
    
    Args:
        clips_data: List of clip dictionaries with 'start' and 'end' keys.
        merged_sections: The sections that were downloaded.
    
    Returns:
        Updated clips with adjusted timestamps.
    """
    if not merged_sections:
        return clips_data
    
    adjusted = []
    for clip in clips_data:
        new_clip = dict(clip)
        if "start" in new_clip:
            new_clip["start"] = compute_section_time_offset(clip["start"], merged_sections)
        if "end" in new_clip:
            new_clip["end"] = compute_section_time_offset(clip["end"], merged_sections)
        if "segments" in new_clip:
            new_clip["segments"] = [
                {
                    **seg,
                    "start": compute_section_time_offset(seg["start"], merged_sections),
                    "end": compute_section_time_offset(seg["end"], merged_sections),
                }
                for seg in clip["segments"]
            ]
        if "lines" in new_clip:
            new_clip["lines"] = [
                {
                    **line,
                    "start": compute_section_time_offset(line["start"], merged_sections),
                    "end": compute_section_time_offset(line["end"], merged_sections),
                }
                for line in clip["lines"]
            ]
        adjusted.append(new_clip)
    
    return adjusted


def list_youtube_playlist(
    playlist_url: str,
    *,
    include_filter: str | None = None,
    exclude_filter: str | None = None,
    timeout_seconds: float = 120.0,
) -> list[dict[str, str]]:
    """Enumerate video entries in a YouTube playlist via yt-dlp.

    Args:
        playlist_url: YouTube playlist URL.
        include_filter: Optional regex pattern; only titles matching are included.
        exclude_filter: Optional regex pattern; titles matching are excluded.
        timeout_seconds: Timeout for yt-dlp subprocess.

    Returns:
        List of dicts with keys: id, title, url (deduplicated by video ID, in playlist order).
    """
    yt_dlp = shutil.which("yt-dlp")
    if not yt_dlp:
        raise RuntimeError("yt-dlp is not installed. Install with: pip install 'podclip[yt]'")

    proc = subprocess.run(
        [
            yt_dlp,
            "--flat-playlist",
            "-J",
            playlist_url,
        ],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp playlist enumeration failed: {proc.stderr.strip()[-400:]}")

    data = json.loads(proc.stdout)
    entries = data.get("entries") or []

    seen_ids: set[str] = set()
    results: list[dict[str, str]] = []
    for e in entries:
        vid = e.get("id") or e.get("url", "")
        title = e.get("title") or ""
        if not vid or vid in seen_ids:
            continue
        if include_filter and not re.search(include_filter, title, re.IGNORECASE):
            continue
        if exclude_filter and re.search(exclude_filter, title, re.IGNORECASE):
            continue
        seen_ids.add(vid)
        url = e.get("url") or f"https://www.youtube.com/watch?v={vid}"
        if not url.startswith("http"):
            url = f"https://www.youtube.com/watch?v={vid}"
        results.append({"id": vid, "title": title, "url": url})

    return results


@dataclass
class PreparedMedia:
    source: MediaSource
    raw_path: Path
    wav_path: Path
    is_temporary: bool
    keep_media: bool = False


@contextmanager
def prepare_media(
    target: str,
    *,
    episode_id: str | None = None,
    title: str | None = None,
    language: str = "de",
    cache_dir: str | Path | None = None,
    sample_rate: int = 16000,
    from_rss: bool = False,
    feed_url: str | None = None,
    guid: str | None = None,
    published_at: str | None = None,
    youtube_video: bool = False,
    youtube_resolution: str = "720",
    keep_media: bool = False,
    keep_media_dir: str | Path | None = None,
) -> Iterator[PreparedMedia]:
    """Acquire audio/video into a temporary workspace (or optional cache) and extract canonical WAV.

    Temporary files are always deleted on exit so full podcast media never lingers in the repo,
    unless keep_media=True (and keep_media_dir is set), in which case the original media file
    is copied to that directory before cleanup.
    """
    kind = detect_source_kind(target, from_rss=from_rss)
    with tempfile.TemporaryDirectory(prefix="podclip_") as tmp:
        tmp_dir = Path(tmp)
        is_temp = True
        media_url: str | None = target if is_url(target) else None
        kept_media_path: Path | None = None

        if is_youtube_url(target):
            raw_path = _download_youtube(
                target,
                tmp_dir,
                video=youtube_video,
                resolution=youtube_resolution,
            )
            default_title = title or raw_path.stem
            if youtube_video:
                kind = "video"
        elif is_url(target):
            parsed_name = Path(urlparse(target).path).name or "episode.mp3"
            if cache_dir:
                cdir = Path(cache_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                key = hashlib.sha1(target.encode("utf-8")).hexdigest()[:12]
                ext = Path(parsed_name).suffix or ".mp3"
                raw_path = cdir / f"{key}{ext}"
                if not raw_path.is_file():
                    _download_http(target, raw_path)
                is_temp = False
            else:
                raw_path = _download_http(target, tmp_dir / parsed_name)
            default_title = title or Path(parsed_name).stem
        else:
            raw_path = Path(target).expanduser().resolve()
            if not raw_path.is_file():
                raise FileNotFoundError(f"Media file not found: {raw_path}")
            is_temp = False
            default_title = title or raw_path.stem

        wav_path = extract_canonical_wav(raw_path, tmp_dir / "canonical_16k.wav", sample_rate=sample_rate)
        duration = probe_duration(wav_path)
        ep_id = slugify_id(episode_id or default_title)

        if keep_media and keep_media_dir:
            kdir = Path(keep_media_dir)
            kdir.mkdir(parents=True, exist_ok=True)
            kept_media_path = kdir / f"{ep_id}{raw_path.suffix}"
            if not kept_media_path.exists():
                shutil.copy2(raw_path, kept_media_path)
            is_temp = False

        source = MediaSource(
            kind=kind,
            episode_id=ep_id,
            title=default_title,
            media_url=media_url,
            media_path=str(kept_media_path) if kept_media_path else (None if is_temp else str(raw_path)),
            duration=round(duration, 3),
            language=language,
            feed_url=feed_url,
            guid=guid,
            published_at=published_at,
        )
        yield PreparedMedia(
            source=source,
            raw_path=kept_media_path or raw_path,
            wav_path=wav_path,
            is_temporary=is_temp,
            keep_media=bool(kept_media_path),
        )
