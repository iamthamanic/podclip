"""Integration tests for Real Speaker vs Spoken Character separation, campaign switching, overrides, and talk mode."""
from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from conftest import make_synthetic_wav
from podclip.config import CampaignConfig, PodclipConfig, parse_cast_overrides
from podclip.exporters import StoryPipeExporter, VideoClipExporter
from podclip.llm import LLMClient
from podclip.manifest import ClipManifest, WordTiming, apply_review_csv, export_review_csv
from podclip.pipeline import analyze_episode
from podclip.transcribe import TranscriptionBackend, TranscriptSegment
from podclip.voices import VoiceDB

import os

STORYPIPE_CANDIDATES = [
    Path(os.environ["STORYPIPE_ROOT"]) if os.environ.get("STORYPIPE_ROOT") else None,
    Path("/workspace/katulu/storypipe"),
    Path(__file__).resolve().parents[2] / "storypipe-consolidate",
    Path(__file__).resolve().parents[2] / "storypipe",
]


def _schema_path(name: str) -> Path:
    for root in STORYPIPE_CANDIDATES:
        if root is None:
            continue
        p = root / "src/storypipe/schemas" / name
        if p.is_file():
            return p
    return Path("/workspace/katulu/storypipe/src/storypipe/schemas") / name


STORYPIPE_PLAN_SCHEMA = _schema_path("episode_plan.v3.schema.json")
STORYPIPE_VOICE_SCHEMA = _schema_path("voice.v1.schema.json")


class _TwoSpeakerMockBackend(TranscriptionBackend):
    name = "mock-two"

    def transcribe(self, wav_path: Path, language: str = "de") -> list[TranscriptSegment]:
        return [
            TranscriptSegment(
                segment_id="seg_0001",
                start=0.5,
                end=2.5,
                text="Ich ziehe mein Schwert!",
                speaker_id="SPEAKER_A",
                words=[WordTiming("Ich", 0.5, 1.0), WordTiming("ziehe", 1.0, 1.5), WordTiming("mein", 1.5, 2.0), WordTiming("Schwert!", 2.0, 2.5)],
            ),
            TranscriptSegment(
                segment_id="seg_0002",
                start=2.8,
                end=4.8,
                text="Der Wirt ruft: Raus aus meiner Taverne!",
                speaker_id="SPEAKER_B",
                words=[WordTiming("Raus", 2.8, 3.8), WordTiming("hier!", 3.8, 4.8)],
            ),
            TranscriptSegment(
                segment_id="seg_0003",
                start=5.0,
                end=7.0,
                text="Kurz OOC: ich brauche noch einen W20.",
                speaker_id="SPEAKER_A",
                words=[WordTiming("Kurz", 5.0, 6.0), WordTiming("OOC", 6.0, 7.0)],
            ),
        ]


def test_same_real_speaker_different_characters_across_campaigns_and_mid_episode_switch(tmp_path: Path) -> None:
    wav_ep = make_synthetic_wav(tmp_path / "ep.wav", duration_s=10.0, freq_hz=220.0)
    db_dir = tmp_path / "voices"
    db = VoiceDB(db_dir)
    # Enroll Max once (matches the 220 Hz synthetic episode audio) with two campaign bindings
    db.enroll(speaker_name="Max", speaker_id="max", campaign_id="vmd-k1", character="Faruk", wav_path=wav_ep)
    db.bind_character(speaker_id="max", campaign_id="vmd-k2", character="Borum")

    cfg = PodclipConfig()
    cfg.voices.db_dir = str(db_dir)
    cfg.campaigns = {
        "vmd-k1": CampaignConfig(campaign_id="vmd-k1", name="Kampagne 1", cast={"max": "Faruk"}),
        "vmd-k2": CampaignConfig(campaign_id="vmd-k2", name="Kampagne 2", cast={"max": "Borum"}),
    }

    def _transport_for_campaign(expected_char: str):
        def _fn(sys_p: str, user_p: str) -> str:
            if "Tagge jede segment_id" in user_p:
                assert "Max" in user_p
                assert expected_char in user_p
                return json.dumps(
                    {
                        "roles": {
                            "seg_0001": expected_char,
                            "seg_0002": "NPC:Wirt",  # mid-episode switch to NPC
                            "seg_0003": "OOC",
                        }
                    }
                )
            return json.dumps(
                {
                    "clips": [
                        {
                            "title": f"Szene mit {expected_char}",
                            "score": 9.1,
                            "reason": "Gute Dynamik",
                            "segment_ids": ["seg_0001", "seg_0002", "seg_0003"],
                        }
                    ]
                }
            )
        return _fn

    # Run in Campaign 1 -> Max voices Faruk
    m_k1 = analyze_episode(
        str(wav_ep),
        cfg,
        episode_id="vmd_k1_01",
        campaign_id="vmd-k1",
        backend=_TwoSpeakerMockBackend(),
        llm_client=LLMClient(cfg.llm, transport=_transport_for_campaign("Faruk")),
    )
    assert m_k1.campaign_id == "vmd-k1"
    assert m_k1.cast_map["max"] == {"speaker_name": "Max", "character": "Faruk"}
    ln0_k1 = m_k1.clips[0].lines[0]
    assert ln0_k1.speaker_id == "max"
    assert ln0_k1.speaker_name == "Max"
    assert ln0_k1.character == "Faruk"
    assert m_k1.clips[0].lines[1].character == "NPC:Wirt"
    assert m_k1.clips[0].lines[2].role == "OOC"
    assert m_k1.clips[0].lines[2].character is None

    # Run in Campaign 2 -> same real speaker Max voices Borum
    m_k2 = analyze_episode(
        str(wav_ep),
        cfg,
        episode_id="vmd_k2_01",
        campaign_id="vmd-k2",
        backend=_TwoSpeakerMockBackend(),
        llm_client=LLMClient(cfg.llm, transport=_transport_for_campaign("Borum")),
    )
    assert m_k2.campaign_id == "vmd-k2"
    assert m_k2.cast_map["max"] == {"speaker_name": "Max", "character": "Borum"}
    assert m_k2.clips[0].lines[0].speaker_name == "Max"
    assert m_k2.clips[0].lines[0].character == "Borum"

    # Run with episode-level --cast-override -> Max voices GastMagier
    overrides = parse_cast_overrides(["max=GastMagier"])
    m_ov = analyze_episode(
        str(wav_ep),
        cfg,
        episode_id="vmd_special",
        campaign_id="vmd-k1",
        cast_overrides=overrides,
        backend=_TwoSpeakerMockBackend(),
        llm_client=LLMClient(cfg.llm, transport=_transport_for_campaign("GastMagier")),
    )
    assert m_ov.cast_map["max"] == {"speaker_name": "Max", "character": "GastMagier"}
    assert m_ov.clips[0].lines[0].character == "GastMagier"

    # Manifest round-trip + CSV character_overrides
    saved = m_k2.save(tmp_path / "k2_manifest.json")
    reloaded = ClipManifest.load(saved)
    assert reloaded.campaign_id == "vmd-k2"
    assert reloaded.clips[0].lines[0].speaker_name == "Max"
    assert reloaded.clips[0].lines[0].character == "Borum"

    import csv

    csv_path = export_review_csv(reloaded, tmp_path / "review.csv")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    rows[0]["status"] = "Go"
    rows[0]["character_overrides"] = "clip_001_L002=NPC:Schmied"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    assert apply_review_csv(reloaded, csv_path) == 1
    assert reloaded.clips[0].status == "approved"
    assert reloaded.clips[0].lines[1].character == "NPC:Schmied"

    # StoryPipe export uses spoken character for cast, keeps speaker_name in metadata, validates against schemas
    sp_out = tmp_path / "sp_out"
    res = StoryPipeExporter().export(reloaded, wav_ep, sp_out, config=cfg, only_approved=True)
    plan = json.loads(Path(res.exported_clips[0]["episode_plan_path"]).read_text(encoding="utf-8"))
    meta = json.loads(Path(res.exported_clips[0]["metadata_path"]).read_text(encoding="utf-8"))

    assert "Borum" in plan["cast"]
    assert "NPC:Schmied" in plan["cast"]
    assert len(plan["blocks"][0]["lines"]) == 2  # OOC filtered out
    assert meta["campaign_id"] == "vmd-k2"
    assert meta["line_provenance"][0]["speaker_name"] == "Max"
    assert meta["line_provenance"][0]["character"] == "Borum"

    plan_schema = json.loads(STORYPIPE_PLAN_SCHEMA.read_text(encoding="utf-8"))
    voice_schema = json.loads(STORYPIPE_VOICE_SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(plan_schema).validate(plan)
    for vp in res.exported_clips[0]["voice_registry_paths"]:
        jsonschema.Draft202012Validator(voice_schema).validate(json.loads(Path(vp).read_text(encoding="utf-8")))


def test_talk_podcast_mode_defaults_character_to_speaker_name_and_skips_ooc(tmp_path: Path) -> None:
    wav_ep = make_synthetic_wav(tmp_path / "talk.wav", duration_s=10.0, freq_hz=220.0)
    db_dir = tmp_path / "voices"
    db = VoiceDB(db_dir)
    db.enroll(speaker_name="Ben", speaker_id="ben", wav_path=wav_ep)

    cfg = PodclipConfig(podcast_mode="talk")
    cfg.voices.db_dir = str(db_dir)

    llm_calls: list[str] = []

    def _talk_transport(sys_p: str, user_p: str) -> str:
        llm_calls.append(user_p)
        # Should NEVER be called with RPG role-tagging prompt in talk mode
        assert "Tagge jede segment_id" not in user_p
        return json.dumps(
            {
                "clips": [
                    {
                        "title": "Talk Highlight",
                        "score": 8.8,
                        "reason": "Starkes Statement",
                        "segment_ids": ["seg_0001", "seg_0002", "seg_0003"],
                    }
                ]
            }
        )

    manifest = analyze_episode(
        str(wav_ep),
        cfg,
        episode_id="talk_ep01",
        title="Talk Folge 1",
        backend=_TwoSpeakerMockBackend(),
        llm_client=LLMClient(cfg.llm, transport=_talk_transport),
    )

    assert len(llm_calls) == 1  # Only clip scoring, no Stage 2 RPG role tagging!
    assert manifest.metadata["podcast_mode"] == "talk"
    clip = manifest.clips[0]
    clip.status = "approved"
    assert len(clip.lines) == 3
    for ln in clip.lines:
        assert ln.character == ln.speaker_name
        assert ln.role == ln.speaker_name
        assert not ln.is_ooc
    assert clip.lines[0].speaker_name == "Ben"
    assert clip.lines[0].character == "Ben"

    # Both StoryPipe and VideoClip exporters preserve all 3 lines cleanly with character == speaker_name
    sp_res = StoryPipeExporter().export(manifest, wav_ep, tmp_path / "talk_sp", config=cfg, only_approved=True)
    plan = json.loads(Path(sp_res.exported_clips[0]["episode_plan_path"]).read_text(encoding="utf-8"))
    assert len(plan["blocks"][0]["lines"]) == 3
    assert "Ben" in plan["cast"]

    vc_res = VideoClipExporter().export(manifest, wav_ep, tmp_path / "talk_vc", config=cfg, only_approved=True)
    vc_meta = json.loads(Path(vc_res.exported_clips[0]["metadata_path"]).read_text(encoding="utf-8"))
    assert vc_meta["podcast_mode"] == "talk"
    assert len(vc_meta["line_provenance"]) == 3
