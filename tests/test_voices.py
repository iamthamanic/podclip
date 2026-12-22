"""Tests for Stage 1 Voice-DB enrollment, cosine matching, and unknown-speaker sample extraction."""
from __future__ import annotations

from pathlib import Path

from conftest import make_synthetic_wav
from podclip.voices import VoiceDB, compute_embedding, extract_unknown_speaker_sample


def test_voice_db_enroll_match_and_size(tmp_path: Path) -> None:
    wav_faruk = make_synthetic_wav(tmp_path / "faruk.wav", duration_s=4.0, freq_hz=220.0)
    wav_gumo = make_synthetic_wav(tmp_path / "gumo.wav", duration_s=4.0, freq_hz=880.0)

    db = VoiceDB(tmp_path / "voices")
    p1 = db.enroll(display_name="Faruk-Spieler", default_role="Faruk", wav_path=wav_faruk)
    p2 = db.enroll(display_name="Gumo-Spieler", default_role="Gumo", wav_path=wav_gumo)

    assert len(db.list_profiles()) == 2
    # Compact JSON (~1-2 KB, definitely < 4 KB, no audio stored)
    for f in (tmp_path / "voices").glob("*.json"):
        assert f.stat().st_size < 4096

    emb_faruk = compute_embedding(wav_faruk)
    matched, score = db.match(emb_faruk, threshold=0.95)
    assert matched is not None
    assert matched.speaker_id == p1.speaker_id
    assert score >= 0.99

    emb_gumo = compute_embedding(wav_gumo)
    matched2, score2 = db.match(emb_gumo, threshold=0.95)
    assert matched2 is not None
    assert matched2.speaker_id == p2.speaker_id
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
