"""End-to-end StoryPipe v3 exporter test with real ffmpeg slicing & real JSON Schema validation."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import jsonschema
import pytest

from podclip.config import PodclipConfig
from podclip.exporters import StoryPipeExporter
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

STORYPIPE_PLAN_SCHEMA = Path("/workspace/katulu/storypipe/src/storypipe/schemas/episode_plan.v3.schema.json")
STORYPIPE_VOICE_SCHEMA = Path("/workspace/katulu/storypipe/src/storypipe/schemas/voice.v1.schema.json")


def test_storypipe_exporter_slices_wavs_and_validates_against_storypipe_schemas(
    synthetic_wav: Path, tmp_path: Path
) -> None:
    co_line = ClipLine(
        line_id="CO01",
        speaker_id="SPEAKER_02",
        role="Gumo",
        text="Ich bin der Finanzprüfer, vertrau mir!",
        start=14.0,
        end=16.5,
        words=[WordTiming("Ich", 14.0, 14.3)],
        is_cold_open=True,
    )
    ooc_line = ClipLine(
        line_id="L001",
        speaker_id="SPEAKER_01",
        role="OOC",
        text="Ich würfle eine zwölf.",
        start=1.0,
        end=3.0,
    )
    faruk_line = ClipLine(
        line_id="L002",
        speaker_id="SPEAKER_01",
        role="Faruk",
        text="Wo ist der Drache?",
        start=4.0,
        end=6.5,
    )
    dm_line = ClipLine(
        line_id="L003",
        speaker_id="SPEAKER_00",
        role="Erzähler",
        text="Der Wirt zeigt schweigend auf den Keller.",
        start=7.0,
        end=10.0,
    )

    clip = ClipCandidate(
        clip_id="clip_001",
        title="Der Finanzprüfer in der Taverne",
        score=9.5,
        reason="Starker Cold-Open + DnD-Humor",
        status="approved",
        cold_open=ColdOpen(start=14.0, end=16.5, reason="2.5s Hook", lines=[co_line]),
        segments=[
            ClipSegment(start=14.0, end=16.5, kind="cold_open"),
            ClipSegment(start=1.0, end=10.0, kind="main"),
        ],
        lines=[ooc_line, faruk_line, dm_line],
        visual_cues=[
            VisualCue(start=14.0, end=15.0, type="punch_zoom", intensity=0.14),
        ],
    )
    manifest = ClipManifest(
        source=MediaSource(kind="audio", episode_id="vmd_105", title="VMD 105", duration=20.0, language="de"),
        clips=[clip],
    )

    exporter = StoryPipeExporter()
    out_dir = tmp_path / "storypipe_out"
    res = exporter.export(manifest, synthetic_wav, out_dir, config=PodclipConfig(), only_approved=True)

    assert len(res.exported_clips) == 1
    clip_info = res.exported_clips[0]
    plan_path = Path(clip_info["episode_plan_path"])
    clip_dir = Path(clip_info["clip_dir"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    # 1. Cold-Open line prepended first, OOC filtered out
    line_ids = [ln["id"] for ln in plan["blocks"][0]["lines"]]
    assert line_ids == ["CO01", "L002", "L003"]
    assert "visual_cues" not in plan  # unused in StoryPipe mode

    # 2. Validate episode.plan.json directly against StoryPipe v3 schema
    if STORYPIPE_PLAN_SCHEMA.is_file():
        schema = json.loads(STORYPIPE_PLAN_SCHEMA.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(plan)
    else:
        pytest.fail(f"StoryPipe schema not found at {STORYPIPE_PLAN_SCHEMA}")

    # 3. Validate each voice registry JSON against StoryPipe voice.v1.schema.json + check WAVs
    voice_schema = json.loads(STORYPIPE_VOICE_SCHEMA.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(voice_schema)
    voice_paths = [Path(p) for p in clip_info["voice_registry_paths"]]
    assert len(voice_paths) == 3  # Gumo, Faruk, Erzähler

    seen_takes = {}
    for vp in voice_paths:
        vdata = json.loads(vp.read_text(encoding="utf-8"))
        validator.validate(vdata)
        assert vdata["provider"] == "import"
        takes = vdata["provider_config"]["takes"]
        for lid, rel_wav in takes.items():
            seen_takes[lid] = rel_wav
            wav_file = clip_dir / rel_wav
            assert wav_file.is_file()
            with wave.open(str(wav_file), "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2
                assert wf.getframerate() == 48000
                assert wf.getnframes() > 48000  # > 1 second

    assert set(seen_takes.keys()) == {"CO01", "L002", "L003"}
