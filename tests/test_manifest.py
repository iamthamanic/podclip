"""Tests for ClipManifest serialization, Cold-Open ordering, visual_cues, and CSV review."""
from __future__ import annotations

import json
from pathlib import Path

from podclip.manifest import (
    ClipCandidate,
    ClipLine,
    ClipManifest,
    ClipSegment,
    ColdOpen,
    MediaSource,
    UnknownSpeaker,
    VisualCue,
    WordTiming,
    apply_review_csv,
    export_review_csv,
)


def _sample_manifest() -> ClipManifest:
    co_line = ClipLine(
        line_id="clip_001_CO01",
        speaker_id="SPEAKER_02",
        role="Gumo",
        text="Ich bin der Finanzprüfer, vertrau mir!",
        start=15.2,
        end=17.8,
        words=[WordTiming("Ich", 15.2, 15.5), WordTiming("bin", 15.5, 15.8)],
        is_cold_open=True,
    )
    ooc_line = ClipLine(
        line_id="clip_001_L001",
        speaker_id="SPEAKER_01",
        role="OOC",
        text="Ich würfle auf Überreden plus drei.",
        start=3.0,
        end=5.6,
    )
    main_line = ClipLine(
        line_id="clip_001_L002",
        speaker_id="SPEAKER_01",
        role="Faruk",
        text="Wo ist der Drache?",
        start=5.8,
        end=8.9,
        words=[
            WordTiming("Wo", 5.8, 6.4),
            WordTiming("ist", 6.4, 7.0),
            WordTiming("der", 7.0, 7.6),
            WordTiming("Drache?", 7.6, 8.9),
        ],
    )
    clip = ClipCandidate(
        clip_id="clip_001",
        title="Gumo der Finanzprüfer",
        score=9.4,
        reason="Starker Twist mit Cold-Open",
        status="candidate",
        cold_open=ColdOpen(start=15.2, end=17.8, reason="Punchy 2.6s hook", lines=[co_line]),
        segments=[
            ClipSegment(start=15.2, end=17.8, kind="cold_open"),
            ClipSegment(start=3.0, end=8.9, kind="main"),
        ],
        lines=[ooc_line, main_line],
        visual_cues=[
            VisualCue(start=15.2, end=16.4, type="punch_zoom", intensity=0.12),
            VisualCue(start=6.0, end=7.5, type="callout_card", text="12 Goldmünzen"),
            VisualCue(start=7.5, end=8.9, type="broll_query", query="medieval tavern dragon"),
        ],
        metadata={"tags": ["dnd", "vmd"], "caption_copy": "Vertrau niemals einem Goblin."},
    )
    return ClipManifest(
        source=MediaSource(kind="audio", episode_id="vmd_042", title="VMD 42", duration=20.0, language="de"),
        clips=[clip],
        unknown_speakers=[UnknownSpeaker(temp_speaker_id="SPEAKER_99", sample_start=1.0, sample_end=7.0)],
    )


def test_manifest_roundtrip_with_visual_cues(tmp_path: Path) -> None:
    manifest = _sample_manifest()
    out = manifest.save(tmp_path / "clip_manifest.json")
    loaded = ClipManifest.load(out)

    assert loaded.source.episode_id == "vmd_042"
    assert len(loaded.clips) == 1
    clip = loaded.clips[0]
    assert clip.cold_open is not None
    assert len(clip.visual_cues) == 3
    assert clip.visual_cues[0].type == "punch_zoom"
    assert clip.visual_cues[0].intensity == 0.12
    assert clip.visual_cues[1].type == "callout_card"
    assert clip.visual_cues[1].text == "12 Goldmünzen"
    assert clip.visual_cues[2].type == "broll_query"
    assert clip.visual_cues[2].query == "medieval tavern dragon"


def test_manifest_loads_without_optional_visual_cues(tmp_path: Path) -> None:
    data = _sample_manifest().to_dict()
    del data["clips"][0]["visual_cues"]
    p = tmp_path / "legacy_manifest.json"
    p.write_text(json.dumps(data), encoding="utf-8")

    loaded = ClipManifest.load(p)
    assert loaded.clips[0].visual_cues == []


def test_ordered_lines_prepends_cold_open_and_filters_ooc() -> None:
    clip = _sample_manifest().clips[0]
    all_lines = clip.ordered_lines(exclude_ooc=False)
    assert [ln.line_id for ln in all_lines] == ["clip_001_CO01", "clip_001_L001", "clip_001_L002"]

    ic_lines = clip.ordered_lines(exclude_ooc=True)
    assert [ln.line_id for ln in ic_lines] == ["clip_001_CO01", "clip_001_L002"]


def test_local_csv_review_workflow(tmp_path: Path) -> None:
    manifest = _sample_manifest()
    csv_path = export_review_csv(manifest, tmp_path / "review.csv")
    text = csv_path.read_text(encoding="utf-8").replace(",candidate,", ",Go,")
    csv_path.write_text(text, encoding="utf-8")

    updated = apply_review_csv(manifest, csv_path)
    assert updated == 1
    assert manifest.clips[0].status == "approved"
    assert len(manifest.approved_clips()) == 1
