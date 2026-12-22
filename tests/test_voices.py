"""Tests for Stage 1 Voice-DB: real speaker enrollment, campaign character bindings, cosine matching."""
from __future__ import annotations

from pathlib import Path

from conftest import make_synthetic_wav
from podclip.voices import VoiceDB, compute_embedding, extract_unknown_speaker_sample


def test_voice_db_real_speaker_across_campaigns_and_size(tmp_path: Path) -> None:
    wav_max = make_synthetic_wav(tmp_path / "max.wav", duration_s=4.0, freq_hz=220.0)
    wav_tim = make_synthetic_wav(tmp_path / "tim.wav", duration_s=4.0, freq_hz=880.0)

    db = VoiceDB(tmp_path / "voices")
    p_max = db.enroll(
        speaker_name="Max",
        speaker_id="max",
        campaign_id="vmd-k1",
        character="Faruk",
        wav_path=wav_max,
    )
    # Bind the exact same real speaker to a different character in Campaign 2
    p_max = db.bind_character(speaker_id="max", campaign_id="vmd-k2", character="Borum")

    p_tim = db.enroll(
        speaker_name="Tim",
        speaker_id="tim",
        default_character="Gumo",
        wav_path=wav_tim,
    )

    assert len(db.list_profiles()) == 2
    for f in (tmp_path / "voices").glob("*.json"):
        assert f.stat().st_size < 4096

    emb_max = compute_embedding(wav_max)
    matched, score = db.match(emb_max, threshold=0.95)
    assert matched is not None
    assert matched.speaker_id == p_max.speaker_id
    assert matched.speaker_name == "Max"
    assert score >= 0.99
    assert matched.resolve_character(campaign_id="vmd-k1") == "Faruk"
    assert matched.resolve_character(campaign_id="vmd-k2") == "Borum"
    # Episode override takes precedence over campaign binding
    assert matched.resolve_character(campaign_id="vmd-k1", cast_overrides={"max": "GastMagier"}) == "GastMagier"
    # Talk mode always defaults to real speaker_name
    assert matched.resolve_character(campaign_id="vmd-k1", podcast_mode="talk") == "Max"

    emb_tim = compute_embedding(wav_tim)
    matched2, score2 = db.match(emb_tim, threshold=0.95)
    assert matched2 is not None
    assert matched2.speaker_id == p_tim.speaker_id
    assert matched2.resolve_character(campaign_id="vmd-k1") == "Gumo"
    assert score2 >= 0.99


def test_extract_unknown_speaker_sample(synthetic_wav: Path, tmp_path: Path) -> None:
    unk = extract_unknown_speaker_sample(
        synthetic_wav,
        temp_speaker_id="GUEST_01",
        start=2.0,
        end=15.0,
        out_dir=tmp_path / "samples",
        max_seconds=6.0,
    )
    assert unk.sample_path is not None
    assert Path(unk.sample_path).is_file()
    assert unk.sample_end == 8.0
