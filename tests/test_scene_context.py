"""Unit & schema tests for GM Scene-Context extraction and StoryPipe v3 handoff."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
import pytest

from podclip.config import PodclipConfig
from podclip.exporters import StoryPipeExporter
from podclip.llm import LLMClient, parse_scene_context_response
from podclip.manifest import (
    ClipCandidate,
    ClipLine,
    ClipManifest,
    ClipSegment,
    ColdOpen,
    LinePerformance,
    MediaSource,
    SceneCharacter,
    SceneContext,
    SceneProp,
    VisualBeat,
    WordTiming,
)
from podclip.pipeline import enrich_clips_scene_context
from podclip.transcribe import TranscriptSegment

STORYPIPE_PLAN_SCHEMA = Path("/workspace/katulu/storypipe/src/storypipe/schemas/episode_plan.v3.schema.json")
STORYPIPE_VOICE_SCHEMA = Path("/workspace/katulu/storypipe/src/storypipe/schemas/voice.v1.schema.json")


def _sample_clip() -> ClipCandidate:
    return ClipCandidate(
        clip_id="clip_035",
        title="Lippenstift im Kampf",
        score=9.5,
        reason="Absurder Kampf-Slapstick",
        status="approved",
        cold_open=ColdOpen(
            start=10.0,
            end=12.0,
            reason="Hook",
            lines=[
                ClipLine(
                    line_id="clip_035_CO01",
                    speaker_id="SPEAKER_00",
                    speaker_name="Jonas",
                    role="Erzähler",
                    text="Du kriegst ein paar Keulen ins Gesicht.",
                    start=10.0,
                    end=12.0,
                    is_cold_open=True,
                )
            ],
        ),
        segments=[
            ClipSegment(start=10.0, end=12.0, kind="cold_open"),
            ClipSegment(start=2.0, end=9.5, kind="main"),
        ],
        lines=[
            ClipLine(
                line_id="clip_035_L001",
                speaker_id="SPEAKER_00",
                speaker_name="Jonas",
                role="Erzähler",
                text="Du versuchst dir Lippenstift aufzutragen.",
                start=2.0,
                end=5.0,
                words=[WordTiming("Du", 2.0, 2.2)],
            ),
            ClipLine(
                line_id="clip_035_L002",
                speaker_id="SPEAKER_01",
                speaker_name="Falk",
                role="Faruk",
                text="Das will ich aber jetzt nicht machen!",
                start=5.5,
                end=9.0,
                words=[WordTiming("Das", 5.5, 5.8)],
            ),
        ],
    )


def test_scene_context_roundtrip_in_manifest(tmp_path: Path) -> None:
    clip = _sample_clip()
    clip.scene_context = SceneContext(
        background_id="frozen_manor_hall",
        background_view="establishing",
        background_exists_in_library=False,
        background_prompt="2D cartoon frozen manor hall with chandelier",
        summary="Faruk lies restrained under a giant rabbit with a club.",
        direction="Center framing on Faruk on the marble floor.",
        mood="absurd_combat",
        characters_in_scene=[
            SceneCharacter(
                name="Faruk",
                role="player_character",
                species="human",
                state="restrained, injured",
                costume_override="torn_robe_lipstick",
                staging="flat on marble floor",
            ),
            SceneCharacter(
                name="Giant Rabbit",
                role="enemy",
                species="monster",
                state="hyperactive",
                staging="jumping on Faruk",
            ),
        ],
        props_needed=[
            SceneProp(id="lipstick", name="Lipstick", description="bright red", holder="Faruk", attach="held"),
            SceneProp(id="wooden_club", name="Club", description="heavy oak", holder="Giant Rabbit", attach="held"),
        ],
        visual_beats=[
            VisualBeat(id="B01.a1", description="Faruk applies lipstick", kind="gesture", line_id="clip_035_L001", actors=["Faruk"]),
        ],
        line_performances={
            "clip_035_CO01": LinePerformance(performance="glee", delivery_style="loud", delivery_intensity=0.85, note="punchy"),
            "clip_035_L001": LinePerformance(performance="deadpan", delivery_style="normal", delivery_intensity=0.7),
            "clip_035_L002": LinePerformance(performance="angry", delivery_style="shout", delivery_intensity=0.95),
        },
        gm_context_excerpt="GM described the giant rabbit bunny-hopping on Faruk.",
        source_window=[0.0, 20.0],
    )
    manifest = ClipManifest(
        source=MediaSource(kind="audio", episode_id="ep_01", title="Test Ep", duration=20.0, language="de"),
        clips=[clip],
    )
    out = manifest.save(tmp_path / "clip_manifest.json")
    loaded = ClipManifest.load(out)
    sc = loaded.clips[0].scene_context
    assert sc is not None
    assert sc.background_id == "frozen_manor_hall"
    assert len(sc.characters_in_scene) == 2
    assert len(sc.props_needed) == 2
    assert sc.line_performances["clip_035_L002"].performance == "angry"
    assert sc.line_performances["clip_035_L002"].delivery_style == "shout"
    assert sc.source_window == [0.0, 20.0]


def test_parse_scene_context_sanitizes_invalid_enums_and_matches_catalog() -> None:
    clip = _sample_clip()
    raw = {
        "background_id": "Snowy Forest Clearing!",
        "background_view": "wide",
        "background_prompt": "Snowy pine forest at twilight",
        "summary": "Cold ambush",
        "direction": "Wide shot in snow",
        "props_needed": [
            {"id": "wooden_club", "name": "Club", "holder": "Faruk", "attach": "held"},
            {"id": "Magic Lipstick!", "name": "Lipstick", "holder": "Faruk", "attach": "invalid_attach"},
        ],
        "visual_beats": [
            {"id": "beat 1!", "kind": "not_a_real_kind", "description": "Club swings"},
        ],
        "line_performances": {
            "clip_035_L001": {"performance": "TOTALLY_INVALID_PERF", "delivery_style": "screaming", "delivery_intensity": 5.0},
            "clip_035_L002": {"performance": "disbelief", "delivery_style": "shout", "delivery_intensity": 0.9},
        },
    }
    sc = parse_scene_context_response(
        raw,
        clip,
        known_backgrounds=["snowy_forest_clearing"],
        known_props=["wooden_club"],
        allowed_performances=["neutral", "disbelief", "glee"],
    )
    assert sc.background_id == "snowy_forest_clearing"
    assert sc.background_exists_in_library is True
    assert sc.props_needed[0].exists_in_library is True
    assert sc.props_needed[1].exists_in_library is False
    assert sc.props_needed[1].attach == "scene"
    assert sc.visual_beats[0].kind == "other"
    assert sc.line_performances["clip_035_L001"].performance == "neutral"
    assert sc.line_performances["clip_035_L001"].delivery_style == "normal"
    assert sc.line_performances["clip_035_L001"].delivery_intensity == 1.0
    assert sc.line_performances["clip_035_L002"].performance == "disbelief"
    assert sc.line_performances["clip_035_L002"].delivery_style == "shout"
    # Applied back to ClipLine
    assert clip.lines[1].performance == "disbelief"


def test_extract_scene_context_sends_surrounding_gm_window() -> None:
    clip = _sample_clip()
    full_segments = [
        TranscriptSegment("seg_01", 0.0, 1.8, "Ihr steht in einer vereisten Villa mit Kronleuchter.", "SPEAKER_00"),
        TranscriptSegment("seg_02", 2.0, 5.0, "Du versuchst dir Lippenstift aufzutragen.", "SPEAKER_00"),
        TranscriptSegment("seg_03", 5.5, 9.0, "Das will ich aber jetzt nicht machen!", "SPEAKER_01"),
        TranscriptSegment("seg_04", 13.0, 15.0, "Alle am Tisch lachen los.", "SPEAKER_00"),
    ]
    captured: dict[str, str] = {}

    def _fake_transport(sys_prompt: str, user_prompt: str) -> str:
        captured["system"] = sys_prompt
        captured["user"] = user_prompt
        return json.dumps(
            {
                "background_id": "frozen_villa_hall",
                "background_view": "establishing",
                "background_prompt": "Frozen villa hall with chandelier",
                "summary": "Battle in frozen villa",
                "direction": "Faruk on the floor with lipstick",
                "mood": "slapstick",
                "characters_in_scene": [
                    {"name": "Faruk", "role": "player_character", "species": "human", "state": "injured"},
                    {"name": "Erzähler", "role": "gm", "species": "human", "state": "narrating"},
                ],
                "props_needed": [{"id": "lipstick", "name": "Lipstick", "holder": "Faruk", "attach": "held"}],
                "visual_beats": [{"id": "B01.a1", "kind": "gesture", "description": "Applies lipstick"}],
                "line_performances": {
                    "clip_035_CO01": {"performance": "glee", "delivery_style": "loud", "delivery_intensity": 0.8},
                    "clip_035_L001": {"performance": "deadpan", "delivery_style": "normal", "delivery_intensity": 0.7},
                    "clip_035_L002": {"performance": "angry", "delivery_style": "shout", "delivery_intensity": 0.9},
                },
            }
        )

    cfg = PodclipConfig()
    llm = LLMClient(cfg.llm, transport=_fake_transport)
    sc = llm.extract_scene_context(clip, full_segments, episode_title="VMD S5 #9")

    assert "vereisten Villa mit Kronleuchter" in captured["user"]
    assert "Alle am Tisch lachen los" in captured["user"]
    assert sc.background_id == "frozen_villa_hall"
    assert sc.line_performances["clip_035_L002"].performance == "angry"


def test_storypipe_exporter_uses_scene_context_writes_brief_and_passes_v3_validation(
    synthetic_wav: Path, tmp_path: Path
) -> None:
    clip = _sample_clip()
    clip.scene_context = SceneContext(
        background_id="opulent_frozen_manor_hall",
        background_view="establishing",
        background_exists_in_library=False,
        background_prompt="Grand manor ballroom with marble floor and cracked chandelier",
        summary="Faruk tries to apply lipstick while beaten by a giant rabbit.",
        direction="Faruk flat on marble floor; giant rabbit bunny-hops with wooden club.",
        mood="absurd_slapstick",
        characters_in_scene=[
            SceneCharacter(
                name="Faruk",
                role="player_character",
                species="human",
                state="restrained on floor",
                costume_override="lipstick_smudge",
                staging="center floor",
            ),
            SceneCharacter(
                name="Giant Rabbit",
                role="enemy",
                species="monster",
                state="hyperactive",
                staging="hopping on Faruk",
            ),
        ],
        props_needed=[
            SceneProp(id="lipstick", name="Lipstick", description="bright red lipstick", holder="Faruk", attach="held"),
            SceneProp(id="wooden_club", name="Club", description="spiked wooden club", holder="Giant Rabbit", attach="held"),
        ],
        visual_beats=[
            VisualBeat(id="B01.a1", description="Faruk pulls out lipstick", kind="prop", line_id="clip_035_L001", actors=["Faruk"]),
            VisualBeat(id="B01.a2", description="Impact stars on club hit", kind="effect", line_id="clip_035_CO01", actors=["Giant Rabbit"]),
        ],
        line_performances={
            "clip_035_CO01": LinePerformance(performance="glee", delivery_style="loud", delivery_intensity=0.85),
            "clip_035_L001": LinePerformance(performance="deadpan", delivery_style="normal", delivery_intensity=0.7),
            "clip_035_L002": LinePerformance(performance="angry", delivery_style="shout", delivery_intensity=0.95),
        },
        gm_context_excerpt="GM describes giant rabbit and frozen manor.",
        source_window=[0.0, 20.0],
    )
    manifest = ClipManifest(
        source=MediaSource(kind="audio", episode_id="vmd_s5_9", title="VMD S5 #9", duration=20.0, language="de"),
        clips=[clip],
    )

    exporter = StoryPipeExporter()
    res = exporter.export(manifest, synthetic_wav, tmp_path / "sp_out", config=PodclipConfig())
    assert len(res.exported_clips) == 1
    info = res.exported_clips[0]

    plan = json.loads(Path(info["episode_plan_path"]).read_text(encoding="utf-8"))
    brief = json.loads(Path(info["scene_brief_path"]).read_text(encoding="utf-8"))

    block = plan["blocks"][0]
    assert block["background"]["id"] == "opulent_frozen_manor_hall"
    assert "giant rabbit" in block["direction"].lower()
    assert any(p["id"] == "lipstick" and p.get("held_by", {}).get("actor") == "actor_faruk" for p in block["props"])
    assert len(block["actions"]) == 2
    line_by_id = {ln["id"]: ln for ln in block["lines"]}
    assert line_by_id["clip_035_CO01"]["performance"] == "glee"
    assert line_by_id["clip_035_L002"]["performance"] == "angry"
    assert line_by_id["clip_035_L002"]["delivery"] == {"style": "shout", "intensity": 0.95}

    # scene_brief.json handoff checks
    assert brief["kind"] == "podclip.storypipe_scene_brief"
    assert brief["background"]["action_needed"] == "generate_new"
    assert len(brief["missing_assets_checklist"]["backgrounds_to_generate"]) == 1
    assert len(brief["missing_assets_checklist"]["props_to_generate"]) == 2
    assert len(brief["missing_assets_checklist"]["non_speaking_npcs_or_creatures"]) == 1
    assert brief["missing_assets_checklist"]["non_speaking_npcs_or_creatures"][0]["name"] == "Giant Rabbit"

    # Validate against StoryPipe v3 JSON Schema + voice.v1 schema + StoryPipe's validate_plan_doc
    if STORYPIPE_PLAN_SCHEMA.is_file():
        schema = json.loads(STORYPIPE_PLAN_SCHEMA.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(plan)
    if STORYPIPE_VOICE_SCHEMA.is_file():
        vschema = json.loads(STORYPIPE_VOICE_SCHEMA.read_text(encoding="utf-8"))
        vvalidator = jsonschema.Draft202012Validator(vschema)
        for vp in info["voice_registry_paths"]:
            vdoc = json.loads(Path(vp).read_text(encoding="utf-8"))
            vvalidator.validate(vdoc)
            assert "performances" in vdoc["capabilities"]

    sp_src = Path("/workspace/katulu/storypipe/src")
    if sp_src.is_dir():
        if str(sp_src) not in sys.path:
            sys.path.insert(0, str(sp_src))
        from storypipe.episode import validate_plan_doc

        errs, _warns = validate_plan_doc(plan)
        assert errs == []


def test_enrich_clips_scene_context_graceful_fallback_when_llm_fails() -> None:
    clip = _sample_clip()
    cfg = PodclipConfig()

    def _failing_transport(_sys: str, _usr: str) -> str:
        raise RuntimeError("offline")

    llm = LLMClient(cfg.llm, transport=_failing_transport)
    count = enrich_clips_scene_context([clip], [], cfg, llm_client=llm, top_n=1)
    assert count == 1
    assert clip.scene_context is not None
    assert clip.scene_context.background_id == "tavern_main"
