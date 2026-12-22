"""Tests for the video_clip exporter (captions + visual_cues + 9:16 MP4 rendering + max_clips)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from podclip.config import PodclipConfig
from podclip.exporters import VideoClipExporter
from podclip.manifest import (
    ClipCandidate,
    ClipLine,
    ClipManifest,
    ClipSegment,
    ColdOpen,
    MediaSource,
    VisualCue,
    WordTiming,
)


def _manifest_with_cues() -> ClipManifest:
    return ClipManifest(
        source=MediaSource(kind="video", episode_id="vid_001", title="Video Podcast 1", duration=12.0, language="de"),
        clips=[
            ClipCandidate(
                clip_id="clip_001",
                title="Zwölf Goldmünzen",
                score=8.9,
                reason="Gute Pointe",
                status="approved",
                lines=[
                    ClipLine(
                        line_id="L001",
                        speaker_id="SPEAKER_01",
                        role="Gumo",
                        text="Ich nehme zwölf Goldmünzen mit!",
                        start=1.0,
                        end=3.5,
                        words=[
                            WordTiming("Ich", 1.0, 1.4),
                            WordTiming("nehme", 1.4, 1.9),
                            WordTiming("zwölf", 1.9, 2.4),
                            WordTiming("Goldmünzen", 2.4, 3.1),
                            WordTiming("mit!", 3.1, 3.5),
                        ],
                    )
                ],
                visual_cues=[
                    VisualCue(start=1.9, end=3.1, type="callout_card", text="12 Goldmünzen"),
                    VisualCue(start=3.0, end=3.5, type="punch_zoom", intensity=0.12),
                ],
                metadata={"tags": ["shorts", "dnd"], "caption_copy": "Klassischer Gumo."},
            )
        ],
    )


def _ffprobe_streams(mp4: Path) -> dict:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height:format=duration",
            "-of",
            "json",
            str(mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_video_clip_exporter_outputs_captions_and_visual_cues(tmp_path: Path) -> None:
    exporter = VideoClipExporter()
    res = exporter.export(_manifest_with_cues(), None, tmp_path / "video_out", config=PodclipConfig(), only_approved=True)
    assert len(res.exported_clips) == 1

    info = res.exported_clips[0]
    assert info["visual_cue_count"] == 2
    assert info["caption_chunk_count"] >= 1
    assert info["status"] == "plan_only"

    plan = json.loads(Path(info["video_clip_plan_path"]).read_text(encoding="utf-8"))
    meta = json.loads(Path(info["metadata_path"]).read_text(encoding="utf-8"))
    assert plan["aspect_ratio"] == "9:16"
    assert len(plan["visual_cues"]) == 2
    assert len(meta["visual_cues"]) == 2
    assert meta["visual_cues"][0]["type"] == "callout_card"
    assert Path(meta["captions_srt"]).is_file()
    assert Path(meta["captions_ass"]).is_file()


def test_video_clip_exporter_render_requires_media(tmp_path: Path) -> None:
    exporter = VideoClipExporter()
    with pytest.raises(FileNotFoundError):
        exporter.export(_manifest_with_cues(), None, tmp_path / "v2", config=PodclipConfig(), render=True)


def test_video_clip_exporter_renders_9x16_video_with_cold_open(tmp_path: Path) -> None:
    src_video = tmp_path / "sample_16x9.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(src_video),
        ],
        check=True,
    )

    manifest = _manifest_with_cues()
    clip = manifest.clips[0]
    clip.cold_open = ColdOpen(
        start=4.0,
        end=5.2,
        reason="Hook",
        lines=[
            ClipLine(
                line_id="CO01",
                speaker_id="SPEAKER_01",
                role="Gumo",
                text="Warte mal, zwölf?!",
                start=4.0,
                end=5.2,
                is_cold_open=True,
            )
        ],
    )
    clip.segments = [
        ClipSegment(start=4.0, end=5.2, kind="cold_open"),
        ClipSegment(start=1.0, end=3.5, kind="main"),
    ]

    exporter = VideoClipExporter()
    res = exporter.export(manifest, src_video, tmp_path / "rendered_video", config=PodclipConfig(), render=True)
    assert len(res.exported_clips) == 1
    info = res.exported_clips[0]
    assert info["status"] == "rendered"
    assert info["render_kind"] in {"video_9x16", "video_9x16_active_speaker"}
    mp4 = Path(info["output_mp4"])
    assert mp4.is_file() and mp4.stat().st_size > 10_000
    assert str(mp4) in res.artifacts

    probe = _ffprobe_streams(mp4)
    v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
    a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
    assert len(v_streams) == 1 and v_streams[0]["width"] == 1080 and v_streams[0]["height"] == 1920
    assert len(a_streams) == 1
    dur = float(probe["format"]["duration"])
    assert 3.2 <= dur <= 4.3  # 1.2s cold open + 2.5s main = 3.7s


def test_video_clip_exporter_renders_9x16_audiogram_fallback(tmp_path: Path) -> None:
    src_wav = tmp_path / "sample_audio.wav"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=520:sample_rate=48000:duration=5",
            "-c:a", "pcm_s16le", str(src_wav),
        ],
        check=True,
    )

    exporter = VideoClipExporter()
    res = exporter.export(_manifest_with_cues(), src_wav, tmp_path / "rendered_audio", config=PodclipConfig(), render=True)
    info = res.exported_clips[0]
    assert info["status"] == "rendered"
    assert info["render_kind"] == "audiogram_9x16"
    mp4 = Path(info["output_mp4"])
    assert mp4.is_file() and mp4.stat().st_size > 10_000

    probe = _ffprobe_streams(mp4)
    v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
    a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
    assert len(v_streams) == 1 and v_streams[0]["width"] == 1080 and v_streams[0]["height"] == 1920
    assert len(a_streams) == 1


def test_video_clip_exporter_max_clips_selects_highest_scoring(tmp_path: Path) -> None:
    manifest = _manifest_with_cues()
    manifest.clips.append(
        ClipCandidate(
            clip_id="clip_002",
            title="Noch besserer Moment",
            score=9.7,
            reason="Top Hook",
            status="approved",
            lines=[
                ClipLine(
                    line_id="L002",
                    speaker_id="SPEAKER_01",
                    role="Faruk",
                    text="Das ist der beste Spruch!",
                    start=0.5,
                    end=2.0,
                )
            ],
        )
    )
    exporter = VideoClipExporter()
    res = exporter.export(manifest, None, tmp_path / "top1", config=PodclipConfig(), max_clips=1)
    assert len(res.exported_clips) == 1
    assert res.exported_clips[0]["clip_id"] == "clip_002"
