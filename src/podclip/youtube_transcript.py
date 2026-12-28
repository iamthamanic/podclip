"""YouTube transcript fast-path: fetch existing subtitles to skip full-episode Whisper for clip discovery.

This module provides:
1. Fetching YouTube manual or auto-generated subtitles via yt-dlp
2. Parsing VTT/JSON3 subtitles into TranscriptSegment format
3. Running Whisper on selected clip segments only for accurate word-level timestamps
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .manifest import WordTiming
from .transcribe import TranscriptSegment


TranscriptSource = Literal["auto", "whisper", "youtube"]


@dataclass
class YouTubeSubtitleResult:
    """Result from fetching YouTube subtitles."""
    segments: list[TranscriptSegment]
    source: Literal["manual", "auto", "none"]
    language: str
    has_word_timings: bool


def _parse_vtt_timestamp(ts: str) -> float:
    """Parse VTT timestamp (HH:MM:SS.mmm or MM:SS.mmm) to seconds."""
    parts = ts.strip().split(":")
    if len(parts) == 3:
        h, m, s = parts
        return float(h) * 3600 + float(m) * 60 + float(s.replace(",", "."))
    elif len(parts) == 2:
        m, s = parts
        return float(m) * 60 + float(s.replace(",", "."))
    return float(ts.replace(",", "."))


def _parse_vtt_file(vtt_path: Path) -> list[TranscriptSegment]:
    """Parse a WebVTT subtitle file into TranscriptSegment format."""
    text = vtt_path.read_text(encoding="utf-8", errors="replace")
    segments: list[TranscriptSegment] = []
    
    # Remove BOM if present
    if text.startswith("\ufeff"):
        text = text[1:]
    
    # Split by double newlines to get cue blocks
    blocks = re.split(r"\n\n+", text)
    seg_idx = 0
    
    for block in blocks:
        lines = block.strip().split("\n")
        if not lines:
            continue
            
        # Skip WEBVTT header and NOTE blocks
        if lines[0].startswith("WEBVTT") or lines[0].startswith("NOTE"):
            continue
        
        # Find timestamp line (contains " --> ")
        timestamp_line = None
        text_start_idx = 0
        for i, line in enumerate(lines):
            if " --> " in line:
                timestamp_line = line
                text_start_idx = i + 1
                break
        
        if not timestamp_line:
            continue
        
        # Parse timestamps
        # Format: 00:00:01.000 --> 00:00:04.000 or with optional cue settings
        ts_match = re.match(r"([\d:,.]+)\s*-->\s*([\d:,.]+)", timestamp_line)
        if not ts_match:
            continue
        
        start = _parse_vtt_timestamp(ts_match.group(1))
        end = _parse_vtt_timestamp(ts_match.group(2))
        
        # Collect text lines
        caption_text = " ".join(lines[text_start_idx:])
        # Remove VTT tags like <c> </c> <00:00:01.000>
        caption_text = re.sub(r"<[^>]+>", "", caption_text).strip()
        
        if not caption_text:
            continue
        
        seg_idx += 1
        # Generate simple word timings by splitting evenly
        words_raw = caption_text.split()
        word_dur = (end - start) / max(1, len(words_raw))
        words = [
            WordTiming(
                word=w,
                start=round(start + i * word_dur, 3),
                end=round(start + (i + 1) * word_dur, 3),
            )
            for i, w in enumerate(words_raw)
        ]
        
        segments.append(
            TranscriptSegment(
                segment_id=f"seg_{seg_idx:04d}",
                start=round(start, 3),
                end=round(end, 3),
                text=caption_text,
                speaker_id="SPEAKER_00",
                words=words,
            )
        )
    
    return segments


def _parse_json3_file(json3_path: Path) -> list[TranscriptSegment]:
    """Parse YouTube's JSON3 subtitle format into TranscriptSegment format."""
    data = json.loads(json3_path.read_text(encoding="utf-8"))
    segments: list[TranscriptSegment] = []
    
    events = data.get("events") or []
    seg_idx = 0
    
    for event in events:
        # Skip non-subtitle events
        if "segs" not in event:
            continue
        
        start_ms = event.get("tStartMs", 0)
        dur_ms = event.get("dDurationMs", 0)
        start = start_ms / 1000.0
        end = (start_ms + dur_ms) / 1000.0
        
        # Collect text from segments
        segs = event.get("segs") or []
        text_parts: list[str] = []
        words: list[WordTiming] = []
        
        for seg in segs:
            seg_text = (seg.get("utf8") or "").strip()
            if not seg_text or seg_text == "\n":
                continue
            
            # JSON3 can have per-word timings via tOffsetMs
            offset_ms = seg.get("tOffsetMs", 0)
            word_start = start + (offset_ms / 1000.0)
            # Estimate word end (next offset or segment end)
            word_end = min(end, word_start + 0.5)
            
            for w in seg_text.split():
                if w.strip():
                    text_parts.append(w)
                    words.append(
                        WordTiming(
                            word=w.strip(),
                            start=round(word_start, 3),
                            end=round(word_end, 3),
                        )
                    )
                    word_start = word_end
                    word_end = min(end, word_start + 0.5)
        
        if not text_parts:
            continue
        
        seg_idx += 1
        segments.append(
            TranscriptSegment(
                segment_id=f"seg_{seg_idx:04d}",
                start=round(start, 3),
                end=round(end, 3),
                text=" ".join(text_parts),
                speaker_id="SPEAKER_00",
                words=words,
            )
        )
    
    return segments


def fetch_youtube_subtitles(
    url: str,
    *,
    language: str = "de",
    prefer_manual: bool = True,
    timeout_seconds: float = 60.0,
) -> YouTubeSubtitleResult:
    """Fetch YouTube subtitles via yt-dlp without downloading the video.
    
    Args:
        url: YouTube video URL.
        language: Preferred subtitle language code (e.g., "de", "en").
        prefer_manual: If True, prefer manual subtitles over auto-generated.
        timeout_seconds: Timeout for yt-dlp subprocess.
    
    Returns:
        YouTubeSubtitleResult with parsed segments and metadata.
    """
    yt_dlp = shutil.which("yt-dlp")
    if not yt_dlp:
        raise RuntimeError("yt-dlp is not installed. Install with: pip install 'podclip[yt]'")
    
    with tempfile.TemporaryDirectory(prefix="podclip_subs_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        
        # First, list available subtitles
        list_cmd = [
            yt_dlp,
            "--list-subs",
            "--skip-download",
            "-J",  # JSON output
            url,
        ]
        
        try:
            proc = subprocess.run(
                list_cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return YouTubeSubtitleResult(
                segments=[],
                source="none",
                language=language,
                has_word_timings=False,
            )
        
        if proc.returncode != 0:
            return YouTubeSubtitleResult(
                segments=[],
                source="none",
                language=language,
                has_word_timings=False,
            )
        
        # Parse available subtitles
        try:
            info = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return YouTubeSubtitleResult(
                segments=[],
                source="none",
                language=language,
                has_word_timings=False,
            )
        
        # Check for manual subtitles
        manual_subs = info.get("subtitles") or {}
        auto_subs = info.get("automatic_captions") or {}
        
        # Determine which subtitle to fetch
        sub_source: Literal["manual", "auto", "none"] = "none"
        sub_lang = language
        
        # Try exact language match first, then prefix match
        def find_lang(subs_dict: dict, lang: str) -> str | None:
            if lang in subs_dict:
                return lang
            # Try prefix match (e.g., "de" matches "de-DE")
            for k in subs_dict:
                if k.startswith(lang) or lang.startswith(k.split("-")[0]):
                    return k
            return None
        
        if prefer_manual:
            found_lang = find_lang(manual_subs, language)
            if found_lang:
                sub_source = "manual"
                sub_lang = found_lang
        
        if sub_source == "none":
            found_lang = find_lang(auto_subs, language)
            if found_lang:
                sub_source = "auto"
                sub_lang = found_lang
        
        if sub_source == "none" and not prefer_manual:
            found_lang = find_lang(manual_subs, language)
            if found_lang:
                sub_source = "manual"
                sub_lang = found_lang
        
        if sub_source == "none":
            return YouTubeSubtitleResult(
                segments=[],
                source="none",
                language=language,
                has_word_timings=False,
            )
        
        # Download the subtitle file
        # Prefer json3 for better word timing, fall back to vtt
        sub_formats = ["json3", "vtt"]
        
        for sub_format in sub_formats:
            download_cmd = [
                yt_dlp,
                "--skip-download",
                "--write-subs" if sub_source == "manual" else "--write-auto-subs",
                "--sub-format", sub_format,
                "--sub-langs", sub_lang,
                "-o", str(tmp_path / "subs.%(ext)s"),
                url,
            ]
            
            try:
                proc = subprocess.run(
                    download_cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                continue
            
            if proc.returncode != 0:
                continue
            
            # Find downloaded subtitle file
            sub_files = list(tmp_path.glob(f"*.{sub_lang}.*"))
            if not sub_files:
                sub_files = list(tmp_path.glob("subs.*"))
            
            if not sub_files:
                continue
            
            sub_file = sub_files[0]
            
            # Parse based on format
            try:
                if sub_file.suffix == ".json3" or "json3" in sub_file.name:
                    segments = _parse_json3_file(sub_file)
                    has_word_timings = True
                else:
                    segments = _parse_vtt_file(sub_file)
                    has_word_timings = False
                
                if segments:
                    return YouTubeSubtitleResult(
                        segments=segments,
                        source=sub_source,
                        language=sub_lang,
                        has_word_timings=has_word_timings,
                    )
            except Exception:
                continue
        
        return YouTubeSubtitleResult(
            segments=[],
            source="none",
            language=language,
            has_word_timings=False,
        )


def transcribe_clip_segments(
    media_path: Path,
    clip_windows: list[tuple[float, float]],
    *,
    backend: str = "auto",
    model: str = "large-v3-turbo",
    language: str = "de",
    padding_seconds: float = 0.5,
) -> dict[tuple[float, float], list[TranscriptSegment]]:
    """Run Whisper transcription on specific clip time windows only.
    
    This is used after YouTube subtitle-based clip discovery to get accurate
    word-level timestamps for the selected clips only.
    
    Args:
        media_path: Path to the audio/video file.
        clip_windows: List of (start, end) time windows to transcribe.
        backend: Transcription backend (auto, mlx, faster-whisper).
        model: Whisper model name.
        language: Audio language.
        padding_seconds: Extra padding around each clip window.
    
    Returns:
        Dict mapping (start, end) windows to their TranscriptSegments.
    """
    from .ingest import extract_canonical_wav
    from .transcribe import get_transcription_backend
    
    if not clip_windows:
        return {}
    
    tr_backend = get_transcription_backend(backend=backend, model=model)
    results: dict[tuple[float, float], list[TranscriptSegment]] = {}
    
    with tempfile.TemporaryDirectory(prefix="podclip_clips_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        
        for idx, (start, end) in enumerate(clip_windows):
            # Add padding
            padded_start = max(0.0, start - padding_seconds)
            padded_end = end + padding_seconds
            
            # Extract clip audio via ffmpeg
            clip_wav = tmp_path / f"clip_{idx:03d}.wav"
            duration = padded_end - padded_start
            
            try:
                proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel", "error",
                        "-y",
                        "-ss", f"{padded_start:.3f}",
                        "-t", f"{duration:.3f}",
                        "-i", str(media_path),
                        "-vn",
                        "-ac", "1",
                        "-ar", "16000",
                        "-c:a", "pcm_s16le",
                        str(clip_wav),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                
                if proc.returncode != 0 or not clip_wav.is_file():
                    results[(start, end)] = []
                    continue
                
                # Transcribe
                segments = tr_backend.transcribe(clip_wav, language=language)
                
                # Adjust timestamps back to original media time
                for seg in segments:
                    seg.start = round(seg.start + padded_start, 3)
                    seg.end = round(seg.end + padded_start, 3)
                    for word in seg.words:
                        word.start = round(word.start + padded_start, 3)
                        word.end = round(word.end + padded_start, 3)
                
                results[(start, end)] = segments
                
            except Exception:
                results[(start, end)] = []
    
    return results


def merge_youtube_and_whisper_segments(
    youtube_segments: list[TranscriptSegment],
    whisper_segments: dict[tuple[float, float], list[TranscriptSegment]],
    clip_windows: list[tuple[float, float]],
) -> list[TranscriptSegment]:
    """Merge YouTube transcript with Whisper-transcribed clip segments.
    
    For clips where Whisper was run, use those segments (better word timings).
    For everything else, keep the YouTube segments.
    
    Args:
        youtube_segments: Full transcript from YouTube subtitles.
        whisper_segments: Whisper segments for specific time windows.
        clip_windows: Time windows that were Whisper-transcribed.
    
    Returns:
        Merged list of TranscriptSegments.
    """
    if not whisper_segments:
        return youtube_segments
    
    # Build a set of time ranges covered by Whisper
    whisper_ranges: list[tuple[float, float]] = []
    for (start, end), segs in whisper_segments.items():
        if segs:
            whisper_ranges.append((start, end))
    
    if not whisper_ranges:
        return youtube_segments
    
    # Filter YouTube segments, keeping only those outside Whisper ranges
    def overlaps_whisper(seg: TranscriptSegment) -> bool:
        for ws, we in whisper_ranges:
            if seg.end > ws and seg.start < we:
                return True
        return False
    
    merged: list[TranscriptSegment] = []
    
    # Add YouTube segments outside Whisper ranges
    for seg in youtube_segments:
        if not overlaps_whisper(seg):
            merged.append(seg)
    
    # Add Whisper segments
    for (start, end), segs in whisper_segments.items():
        merged.extend(segs)
    
    # Sort by start time and re-number segment IDs
    merged.sort(key=lambda s: (s.start, s.end))
    for idx, seg in enumerate(merged, start=1):
        seg.segment_id = f"seg_{idx:04d}"
    
    return merged
