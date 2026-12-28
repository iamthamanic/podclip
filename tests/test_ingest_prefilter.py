"""Tests for RSS parsing, GUID deduplication, YouTube playlist parsing, and audio energy pre-filter."""
from __future__ import annotations

import json
import math
import re
import wave
from pathlib import Path

import numpy as np

from podclip.ingest import EpisodeStateStore, is_youtube_url, list_youtube_playlist, parse_rss_xml
from podclip.prefilter import detect_energy_windows

SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Verprügelt mit Drachen</title>
    <item>
      <title>Folge 105 - Der Drache im Keller</title>
      <guid>vmd-guid-105</guid>
      <pubDate>Tue, 22 Dec 2026 10:00:00 +0100</pubDate>
      <enclosure url="https://cdn.example.com/vmd/105.mp3" length="123456" type="audio/mpeg" />
      <itunes:duration>01:24:10</itunes:duration>
    </item>
    <item>
      <title>Folge 104 - Die Taverne</title>
      <guid>vmd-guid-104</guid>
      <enclosure url="https://cdn.example.com/vmd/104.mp3" length="123456" type="audio/mpeg" />
    </item>
  </channel>
</rss>
"""


def test_parse_rss_and_state_dedup(tmp_path: Path) -> None:
    eps = parse_rss_xml(SAMPLE_RSS, feed_url="https://example.com/feed.xml")
    assert len(eps) == 2
    assert eps[0].guid == "vmd-guid-105"
    assert eps[0].media_url == "https://cdn.example.com/vmd/105.mp3"

    store = EpisodeStateStore(tmp_path / "state.json")
    assert not store.is_processed(eps[0].guid)
    store.mark_processed(eps[0].guid)
    reloaded = EpisodeStateStore(tmp_path / "state.json")
    assert reloaded.is_processed(eps[0].guid)
    assert not reloaded.is_processed(eps[1].guid)


def test_prefilter_detects_high_energy_window(tmp_path: Path) -> None:
    sr = 16000
    duration = 30.0
    t = np.arange(int(sr * duration), dtype=np.float32) / sr
    # Quiet baseline across 30s + loud energetic burst from 10s to 18s
    sig = 0.03 * np.sin(2.0 * math.pi * 220.0 * t)
    burst_mask = (t >= 10.0) & (t <= 18.0)
    sig[burst_mask] = 0.65 * np.sin(2.0 * math.pi * 660.0 * t[burst_mask])
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)

    wav_path = tmp_path / "energy_test.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    windows = detect_energy_windows(wav_path, window_seconds=8.0, step_seconds=2.0, min_score=0.5)
    assert len(windows) >= 1
    assert any(w.start <= 12.0 and w.end >= 14.0 for w in windows)


def test_is_youtube_url_detection() -> None:
    """Test YouTube URL detection."""
    assert is_youtube_url("https://www.youtube.com/watch?v=abc123")
    assert is_youtube_url("https://youtube.com/watch?v=abc123")
    assert is_youtube_url("https://youtu.be/abc123")
    assert is_youtube_url("https://m.youtube.com/watch?v=abc123")
    assert not is_youtube_url("https://example.com/video.mp4")
    assert not is_youtube_url("https://vimeo.com/123456")
    assert not is_youtube_url("/local/path/to/file.mp4")
