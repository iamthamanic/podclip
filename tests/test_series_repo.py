"""Tests for generic StoryPipe Series-Repo loader, config cleanup, LLM injection & exporter integration."""
from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import pytest

from podclip.cli import build_parser
from podclip.config import PodclipConfig, StoryPipeConfig, load_config
from podclip.exporters.storypipe import StoryPipeExporter
from podclip.llm import LLMClient, parse_scene_context_response
from podclip.manifest import (
    ClipCandidate,
    ClipLine,
    ClipManifest,
    ClipSegment,
    MediaSource,
    SceneCharacter,
    SceneContext,
    SceneProp,
)
from podclip.series_repo import apply_series_repo, load_series_repo, merge_into_config
from podclip.transcribe import TranscriptSegment


def _make_wav(path: Path, duration_s: float = 4.0, sr: int = 16000) -> Path:
    n = int(duration_s * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            val = int(12000 * math.sin(2 * math.pi * 220 * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return path


def _build_mock_series_repo(root: Path) -> Path:
    """Create a realistic StoryPipe series repo with registry/, library/, and docs/CHARACTER_BIBLE.md."""
    (root / "registry" / "characters").mkdir(parents=True)
    (root / "library" / "series" / "backgrounds" / "tavern_brawl").mkdir(parents=True)
    (root / "library" / "series" / "backgrounds" / "snowy_pass").mkdir(parents=True)
    (root / "library" / "series" / "props").mkdir(parents=True)
    (root / "library" / "series" / "props" / "lipstick.svg").write_text("<svg/>", encoding="utf-8")
    (root / "library" / "series" / "props" / "wooden_club.svg").write_text("<svg/>", encoding="utf-8")
    (root / "library" / "hd" / "faruk_snail_hd" / "outfits").mkdir(parents=True)
    (root / "library" / "hd" / "faruk_snail_hd" / "outfits" / "bard_tunic.svg").write_text("<svg/>", encoding="utf-8")
    (root / "library" / "hd" / "gumo_hd").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)

    (root / "storypipe.project.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "name": "vmd",
                "title": "Verprügelt mit Drachen",
                "paths": {"library": "library", "registry": "registry"},
            }
        ),
        encoding="utf-8",
    )

    (root / "registry" / "characters" / "faruk.json").write_text(
        json.dumps(
            {
                "kind": "storypipe.character",
                "character_id": "faruk",
                "display_name": "Faruk",
                "rig": "faruk_snail_hd",
                "species": "Schneggl",
                "description": "1.55m brown slug bard without a shell",
                "voices": {"de": "faruk.de"},
            }
        ),
        encoding="utf-8",
    )
    (root / "registry" / "characters" / "gumo.json").write_text(
        json.dumps(
            {
                "kind": "storypipe.character",
                "character_id": "gumo",
                "display_name": "Gumo",
                "rig": "gumo_hd",
                "species": "Mensch",
                "description": "Human barbarian with long brown hair",
                "voices": {"de": "gumo.de"},
            }
        ),
        encoding="utf-8",
    )

    (root / "docs" / "CHARACTER_BIBLE.md").write_text(
        "# Character Bible\n\n"
        "## Faruk (Faruk Eisenbusen) – gespielt von Falk\n"
        "- **Spezies:** Schneggl (Background Folk Hero) · **Klasse:** Bard\n"
        "- **Aussehen:** 1,55 m große braune Nacktschnecke ohne Schale, Augen auf Fühlern.\n\n"
        "## Gumo (Gumo Krötering) – gespielt von Ivan\n"
        "- **Spezies:** Mensch (Outlander)\n"
        "- **Aussehen:** Lange braune Haare, blasse Haut, Knochen-Tattoo am linken Unterarm.\n",
        encoding="utf-8",
    )
    return root


def test_no_hardcoded_vmd_defaults_in_config():
    cfg = PodclipConfig()
    sp = StoryPipeConfig()
    assert cfg.podcast_name == ""
    assert cfg.known_roles == ["Erzähler", "OOC"]
    assert "Faruk" not in cfg.known_roles
    assert "Gumo" not in cfg.known_roles
    assert sp.role_rigs == {}
    assert sp.series_repo == ""


def test_load_series_repo_structured_and_markdown(tmp_path: Path):
    repo = _build_mock_series_repo(tmp_path / "vmd-mock")
    ctx = load_series_repo(repo)

    assert ctx.series_name == "vmd"
    assert ctx.series_title == "Verprügelt mit Drachen"
    assert "Faruk" in ctx.characters
    assert "Gumo" in ctx.characters

    faruk = ctx.characters["Faruk"]
    assert faruk.species == "Schneggl"
    assert faruk.rig == "faruk_snail_hd"
    assert faruk.voice_profile == "faruk.de"
    assert "Faruk Eisenbusen" in faruk.aliases
    assert "Nacktschnecke" in faruk.appearance
    assert "bard_tunic" in faruk.outfits

    gumo = ctx.characters["Gumo"]
    assert gumo.species == "Mensch"
    assert gumo.rig == "gumo_hd"

    assert set(ctx.known_backgrounds.keys()) == {"snowy_pass", "tavern_brawl"}
    assert set(ctx.known_props.keys()) == {"lipstick", "wooden_club"}
    assert "faruk_snail_hd" in ctx.known_rigs
    assert "gumo_hd" in ctx.known_rigs

    with pytest.raises(FileNotFoundError):
        load_series_repo(tmp_path / "does-not-exist")


def test_merge_into_config_respects_user_overrides(tmp_path: Path):
    repo = _build_mock_series_repo(tmp_path / "vmd-mock")
    ctx = load_series_repo(repo)

    cfg = PodclipConfig()
    cfg.storypipe.role_rigs["Faruk"] = {"rig": "custom_faruk_rig", "species": "custom_slug"}
    cfg.storypipe.known_backgrounds = ["custom_bg"]

    merge_into_config(cfg, ctx)

    # Explicit user override is preserved
    assert cfg.storypipe.role_rigs["Faruk"]["rig"] == "custom_faruk_rig"
    assert cfg.storypipe.role_rigs["Faruk"]["species"] == "custom_slug"
    # Unspecified character populated from series repo
    assert cfg.storypipe.role_rigs["Gumo"]["rig"] == "gumo_hd"
    assert cfg.storypipe.role_rigs["Gumo"]["species"] == "Mensch"
    # Backgrounds/props/rigs merged cleanly
    assert cfg.storypipe.known_backgrounds[0] == "custom_bg"
    assert "tavern_brawl" in cfg.storypipe.known_backgrounds
    assert "lipstick" in cfg.storypipe.known_props
    assert "Faruk" in cfg.known_roles and "Gumo" in cfg.known_roles
    assert cfg.podcast_name == "Verprügelt mit Drachen"


def test_load_config_auto_loads_series_repo_from_yaml_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _build_mock_series_repo(tmp_path / "vmd-mock")
    cfg_yaml = tmp_path / "podclip.yaml"
    cfg_yaml.write_text(
        f"storypipe:\n  series_repo: {repo}\n",
        encoding="utf-8",
    )

    cfg = load_config(cfg_yaml)
    assert cfg.storypipe.role_rigs["Faruk"]["species"] == "Schneggl"
    assert cfg.storypipe.role_rigs["Gumo"]["species"] == "Mensch"

    # Also works via PODCLIP_SERIES_REPO env var without YAML
    monkeypatch.setenv("PODCLIP_SERIES_REPO", str(repo))
    cfg_env = load_config(None)
    assert cfg_env.storypipe.role_rigs["Faruk"]["rig"] == "faruk_snail_hd"


def test_llm_prompt_injects_character_bible_and_enforces_species(tmp_path: Path):
    repo = _build_mock_series_repo(tmp_path / "vmd-mock")
    cfg = PodclipConfig()
    apply_series_repo(cfg, repo)

    clip = ClipCandidate(
        clip_id="clip_001",
        title="Lippenstift im Kampf",
        score=0.92,
        reason="Absurd bard move",
        segments=[ClipSegment(start=10.0, end=14.0, kind="main")],
        lines=[
            ClipLine(
                line_id="L001",
                start=10.0,
                end=12.0,
                speaker_id="falk",
                speaker_name="Falk",
                character="Faruk",
                role="Faruk",
                text="Ich trage Lippenstift auf!",
            ),
            ClipLine(
                line_id="L002",
                start=12.0,
                end=14.0,
                speaker_id="ivan",
                speaker_name="Ivan",
                character="Gumo",
                role="Gumo",
                text="Bist du wahnsinnig?",
            ),
        ],
    )
    segs = [
        TranscriptSegment(segment_id="s1", start=2.0, end=8.0, speaker_id="gm", text="Ihr kämpft in einer Taverne."),
        TranscriptSegment(segment_id="s2", start=10.0, end=12.0, speaker_id="falk", text="Ich trage Lippenstift auf!"),
    ]

    captured_prompts: list[tuple[str, str]] = []

    class FakeLLM(LLMClient):
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            captured_prompts.append((system_prompt, user_prompt))
            # Deliberately return wrong species ('human' and 'goblin') to verify post-parse canonicalization
            return json.dumps(
                {
                    "background_id": "tavern_brawl",
                    "background_view": "establishing",
                    "background_prompt": "Chaotic fantasy tavern brawl",
                    "summary": "Faruk puts on lipstick during a fight",
                    "direction": "Faruk casually applies lipstick while Gumo stares",
                    "mood": "absurd",
                    "characters_in_scene": [
                        {"name": "Faruk", "role": "player_character", "species": "human", "state": "calm"},
                        {"name": "Gumo", "role": "player_character", "species": "goblin", "state": "shocked"},
                    ],
                    "props_needed": [{"id": "lipstick", "name": "Lipstick", "holder": "Faruk", "attach": "held"}],
                    "visual_beats": [{"id": "B01.a1", "kind": "prop", "description": "Applies lipstick", "actors": ["Faruk"]}],
                    "line_performances": {
                        "L001": {"performance": "smug", "delivery_style": "normal", "delivery_intensity": 0.7},
                        "L002": {"performance": "disbelief", "delivery_style": "loud", "delivery_intensity": 0.9},
                    },
                }
            )

    llm = FakeLLM(cfg.llm)
    sc = llm.extract_scene_context(
        clip,
        segs,
        known_backgrounds=cfg.storypipe.known_backgrounds,
        known_props=cfg.storypipe.known_props,
        character_profiles=cfg.storypipe.character_notes,
    )

    # Prompt received real species & appearance from the series repo
    assert len(captured_prompts) == 1
    sys_p, usr_p = captured_prompts[0]
    assert "SERIES CHARACTER BIBLE" in sys_p
    assert "species=Schneggl" in usr_p
    assert "Nacktschnecke" in usr_p
    assert "species=Mensch" in usr_p

    # Even though fake LLM returned human/goblin, canonical species/rig were enforced!
    by_name = {c.name: c for c in sc.characters_in_scene}
    assert by_name["Faruk"].species == "Schneggl"
    assert by_name["Faruk"].rig_hint == "faruk_snail_hd"
    assert by_name["Gumo"].species == "Mensch"
    assert by_name["Gumo"].rig_hint == "gumo_hd"
    assert sc.background_exists_in_library is True
    assert sc.props_needed[0].exists_in_library is True


def test_storypipe_exporter_uses_series_repo_assets_and_species(tmp_path: Path):
    repo = _build_mock_series_repo(tmp_path / "vmd-mock")
    wav_path = _make_wav(tmp_path / "ep.wav", duration_s=5.0)
    cfg = PodclipConfig()
    apply_series_repo(cfg, repo)

    sc = SceneContext(
        background_id="tavern_brawl",
        background_view="establishing",
        background_exists_in_library=True,
        background_prompt="Tavern interior",
        summary="Brawl",
        direction="Faruk & Gumo react",
        characters_in_scene=[
            SceneCharacter(name="Faruk", role="player_character", species="human", state="calm"),
            SceneCharacter(name="Gumo", role="player_character", species="goblin", state="angry"),
        ],
        props_needed=[
            SceneProp(id="lipstick", name="Lipstick", holder="Faruk", attach="held"),
            SceneProp(id="golden_candle", name="Candle", holder="Gumo", attach="held"),
        ],
    )
    clip = ClipCandidate(
        clip_id="clip_001",
        title="Brawl Test",
        score=0.95,
        reason="Funny",
        segments=[ClipSegment(start=0.5, end=3.5, kind="main")],
        lines=[
            ClipLine(
                line_id="L001",
                start=0.5,
                end=2.0,
                speaker_id="falk",
                speaker_name="Falk",
                character="Faruk",
                role="Faruk",
                text="Test Faruk",
            ),
            ClipLine(
                line_id="L002",
                start=2.0,
                end=3.5,
                speaker_id="ivan",
                speaker_name="Ivan",
                character="Gumo",
                role="Gumo",
                text="Test Gumo",
            ),
        ],
        scene_context=sc,
    )
    manifest = ClipManifest(
        source=MediaSource(episode_id="vmd_test", title="Test Ep", kind="audio", media_path=str(wav_path), language="de"),
        clips=[clip],
    )

    exporter = StoryPipeExporter()
    res = exporter.export(manifest, wav_path, tmp_path / "out", config=cfg)
    assert len(res.exported_clips) == 1

    plan = json.loads(Path(res.exported_clips[0]["episode_plan_path"]).read_text(encoding="utf-8"))
    brief = json.loads(Path(res.exported_clips[0]["scene_brief_path"]).read_text(encoding="utf-8"))

    # Plan cast has real species & rigs from series repo
    assert plan["cast"]["Faruk"]["rig"] == "faruk_snail_hd"
    assert plan["cast"]["Faruk"]["species"] == "Schneggl"
    assert plan["cast"]["Gumo"]["rig"] == "gumo_hd"
    assert plan["cast"]["Gumo"]["species"] == "Mensch"

    # Scene brief accurately marks existing vs new assets
    assert brief["background"]["action_needed"] == "reuse_existing"
    checklist = brief["missing_assets_checklist"]
    assert checklist["backgrounds_to_reuse"] == ["tavern_brawl"]
    assert checklist["backgrounds_to_generate"] == []
    assert checklist["props_to_reuse"] == ["lipstick"]
    assert [p["id"] for p in checklist["props_to_generate"]] == ["golden_candle"]
    rigs_by_char = {r["character"]: r for r in checklist["rigs_to_verify_or_create"]}
    assert rigs_by_char["Faruk"]["exists_in_library"] is True
    assert rigs_by_char["Faruk"]["action_needed"] == "reuse_existing"
    assert rigs_by_char["Faruk"]["series_voice_profile"] == "faruk.de"


def test_cli_series_repo_flag_on_subcommands():
    parser = build_parser()
    for argv in [
        ["analyze", "--input", "ep.mp3", "--out", "m.json", "--series-repo", "/tmp/repo"],
        ["backfill", "--rss", "https://example.com/rss", "--out-dir", "/tmp/o", "--series-repo", "/tmp/repo"],
        ["enrich-scenes", "--manifest", "m.json", "--transcript", "t.json", "--series-repo", "/tmp/repo"],
        ["export", "--manifest", "m.json", "--mode", "storypipe", "--out", "/tmp/o", "--series-repo", "/tmp/repo"],
    ]:
        args = parser.parse_args(argv)
        assert args.series_repo == "/tmp/repo"


@pytest.mark.skipif(not Path("/workspace/vmd-series").is_dir(), reason="vmd-series not present")
def test_real_vmd_series_repo_smoke():
    ctx = load_series_repo("/workspace/vmd-series")
    assert "Faruk" in ctx.characters
    assert "Gumo" in ctx.characters
    assert ctx.characters["Faruk"].species.lower() == "schneggl"
    assert "Nacktschnecke" in ctx.characters["Faruk"].appearance
    assert ctx.characters["Gumo"].species.lower() in {"mensch", "human"}


@pytest.mark.skipif(not Path("/workspace/katulu/world_bible").is_dir(), reason="katulu world_bible not present")
def test_real_katulu_world_bible_smoke():
    ctx = load_series_repo("/workspace/katulu/world_bible")
    assert ctx.series_name == "katulu"
    assert "Katulu" in ctx.characters
    assert ctx.characters["Katulu"].species == "vampire"
    assert ctx.characters["Katulu"].rig == "katulu_hd"
    assert "pharma_lab" in ctx.known_backgrounds
    assert "laptop" in ctx.known_props
    assert "katulu_hd" in ctx.known_rigs
