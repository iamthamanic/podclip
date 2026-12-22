"""Tests for the v2 video_clip exporter interface (captions + visual_cues + metadata)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from podclip.config import PodclipConfig
from podclip.exporters import VideoClipExporter
from podclip.manifest import (
    ClipCandidate,
    ClipLine,
    ClipManifest,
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


def test_video_clip_exporter_outputs_captions_and_visual_cues(tmp_path: Path) -> None:
    exporter = VideoClipExporter()
    res = exporter.export(_manifest_with_cues(), None, tmp_path / "video_out", config=PodclipConfig(), only_approved=True)
    assert len(res.exported_clips) == 1

    info = res.exported_clips[0]
    assert info["visual_cue_count"] == 2
    assert info["caption_chunk_count"] >= 1

    plan = json.loads(Path(info["video_clip_plan_path"]).read_text(encoding="utf-8"))
    meta = json.loads(Path(info["metadata_path"]).read_text(encoding="utf-8"))
    assert plan["aspect_ratio"] == "9:16"
    assert len(plan["visual_cues"]) == 2
    assert len(meta["visual_cues"]) == 2
    assert meta["visual_cues"][0]["type"] == "callout_card"
    assert Path(meta["captions_srt"]).is_file()


def test_video_clip_exporter_render_flag_raises_not_implemented(tmp_path: Path) -> None:
    exporter = VideoClipExporter()
    with pytest.raises(NotImplementedError):
        exporter.export(_manifest_with_cues(), None, tmp_path / "v2", config=PodclipConfig(), render=True)
