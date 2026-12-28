"""Tests for Active-Speaker 9:16 Cropping & VideoClipExporter integration."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from podclip.active_speaker import (
    SceneTrack,
    TrackSample,
    build_editorial_crop_plan,
    clamp_crop_x,
    compute_crop_dimensions,
    detect_scene_cuts_from_signals,
)
from podclip.config import PodclipConfig
from podclip.exporters.video_clip import VideoClipExporter
from podclip.manifest import (
    ClipCandidate,
    ClipLine,
    ClipManifest,
    ClipSegment,
    MediaSource,
    WordTiming,
)


def test_compute_crop_dimensions_and_clamping() -> None:
    cw, ch = compute_crop_dimensions(1920, 1012, 1080, 1920)
    assert cw == 568
    assert ch == 1012
    assert cw % 2 == 0 and ch % 2 == 0

    # Left-edge clamp
    assert clamp_crop_x(120.0, cw, 1920) == 0
    # Right-edge clamp
    assert clamp_crop_x(1850.0, cw, 1920) == 1920 - cw
    # Center speaker
    assert clamp_crop_x(960.0, cw, 1920) == 960 - cw // 2


def test_detect_scene_cuts_from_signals_and_known_cuts() -> None:
    timestamps = [0.5, 1.0, 1.5, 2.0, 2.1, 4.0, 6.0]
    spatial_diffs = [0.02, 0.03, 0.22, 0.02, 0.25, 0.03, 0.04]
    hist_corrs = [0.98, 0.97, 0.90, 0.98, 0.85, 0.60, 0.96]

    cuts = detect_scene_cuts_from_signals(
        timestamps,
        spatial_diffs,
        hist_corrs,
        spatial_threshold=0.15,
        hist_corr_threshold=0.72,
        min_scene_seconds=0.3,
        known_cut_times=[1.48, 5.0],
        duration=8.0,
    )
    # 1.5 was within 0.25s of known cut 1.48 -> replaced by exact 1.48
    # 2.1 passed debounce (>0.3s after 1.5)
    # 4.0 triggered by hist_corr < 0.72
    # 5.0 added as known cut
    assert cuts == [1.48, 2.1, 4.0, 5.0]


def test_editorial_crop_plan_fallback_when_no_faces() -> None:
    intervals = build_editorial_crop_plan(
        [(0.0, 5.0, [])],
        source_width=1920,
        source_height=1080,
        duration=5.0,
    )
    assert len(intervals) == 1
    iv = intervals[0]
    assert iv.start == 0.0 and iv.end == 5.0
    assert iv.reason == "fallback_center"
    assert iv.faces_in_scene == 0
    assert iv.crop_x == (1920 - iv.crop_w) // 2


def test_editorial_crop_plan_hold_hysteresis_and_scene_cuts() -> None:
    # Scene 1 (0..6s): two speakers at x=300 (left) and x=1500 (right)
    # Left speaks 0..2.5s, Right takes over strongly at 2.6..6.0s
    t_left = SceneTrack(
        track_id=1,
        samples=[
            TrackSample(time=t * 0.2, cx=300.0, cy=400.0, w=150.0, h=180.0, activity=0.20 if t * 0.2 < 2.5 else 0.02)
            for t in range(30)
        ],
    )
    t_right = SceneTrack(
        track_id=2,
        samples=[
            TrackSample(time=t * 0.2, cx=1500.0, cy=400.0, w=150.0, h=180.0, activity=0.02 if t * 0.2 < 2.5 else 0.22)
            for t in range(30)
        ],
    )
    # Scene 2 (6..9s): single speaker centered at x=960
    t_single = SceneTrack(
        track_id=3,
        samples=[
            TrackSample(time=6.0 + t * 0.2, cx=960.0, cy=400.0, w=200.0, h=240.0, activity=0.15)
            for t in range(15)
        ],
    )

    intervals = build_editorial_crop_plan(
        [(0.0, 6.0, [t_left, t_right]), (6.0, 9.0, [t_single])],
        source_width=1920,
        source_height=1080,
        duration=9.0,
        min_hold_seconds=1.8,
        switch_hysteresis=1.25,
    )
    assert len(intervals) == 3
    # Interval 0: initial left speaker, held >= 1.8s
    assert intervals[0].start == 0.0
    assert intervals[0].reason == "initial"
    assert intervals[0].track_id == 1
    assert intervals[0].crop_x == 0  # clamped left
    assert (intervals[0].end - intervals[0].start) >= 1.8

    # Interval 1: speaker switch to right speaker
    assert intervals[1].reason == "speaker_switch"
    assert intervals[1].track_id == 2
    assert intervals[1].crop_x > 1000
    assert intervals[1].end == 6.0

    # Interval 2: hard scene cut to single speaker
    assert intervals[2].start == 6.0
    assert intervals[2].end == 9.0
    assert intervals[2].reason == "scene_cut"
    assert intervals[2].track_id == 3
    assert intervals[2].faces_in_scene == 1


try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False


import pytest


@pytest.mark.skipif(not HAS_OPENCV, reason="OpenCV not installed")
def test_video_clip_exporter_render_with_active_speaker_e2e(tmp_path: Path) -> None:
    src_mp4 = tmp_path / "synthetic_16x9.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=25:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
    )

    manifest = ClipManifest(
        source=MediaSource(kind="video", episode_id="ep_asd_test", title="ASD Test", media_path=str(src_mp4), duration=3.0, language="de"),
        clips=[
            ClipCandidate(
                clip_id="clip_001",
                title="Synthetic Test",
                score=9.0,
                reason="Test clip",
                status="approved",
                segments=[ClipSegment(start=0.0, end=2.5, kind="main")],
                lines=[
                    ClipLine(
                        line_id="L1",
                        speaker_id="SPK_1",
                        role="Host",
                        text="Hallo Welt",
                        start=0.2,
                        end=1.8,
                        words=[
                            WordTiming(word="Hallo", start=0.2, end=0.9),
                            WordTiming(word="Welt", start=1.0, end=1.8),
                        ],
                    )
                ],
            )
        ],
    )

    exporter = VideoClipExporter()
    cfg = PodclipConfig()
    out_dir = tmp_path / "out"
    res = exporter.export(
        manifest,
        src_mp4,
        out_dir,
        config=cfg,
        render=True,
    )
    assert len(res.exported_clips) == 1
    info = res.exported_clips[0]
    assert info["status"] == "rendered"
    assert info["render_kind"] == "video_9x16_active_speaker"

    out_mp4 = Path(info["output_mp4"])
    assert out_mp4.is_file() and out_mp4.stat().st_size > 10_000

    plan = json.loads(Path(info["video_clip_plan_path"]).read_text(encoding="utf-8"))
    assert "crop_intervals" in plan and len(plan["crop_intervals"]) >= 1
    assert plan["active_speaker"]["source_width"] == 1280
    assert plan["active_speaker"]["source_height"] == 720

    # Verify rendered dimensions via ffprobe
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.strip() == "1080x1920"
