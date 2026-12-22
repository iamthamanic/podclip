"""Tests for StoryPipe-ported word-chunk caption logic."""
from __future__ import annotations

from podclip.captions import (
    build_caption_chunks,
    chunk_words,
    chunks_to_srt,
    norm,
    tokens,
    wrap,
)
from podclip.manifest import ClipLine, WordTiming


def test_norm_and_tokens_german() -> None:
    assert norm("Straße!") == "strasse"
    assert norm("Überreden?") == "uberreden"
    assert tokens("Hallo Welt, wo ist der Drache?") == ["Hallo", "Welt", "wo", "ist", "der", "Drache"]


def test_chunk_words_rebalances_and_respects_standalone() -> None:
    words = [
        {"text": w, "start": i * 0.3, "end": (i + 1) * 0.3}
        for i, w in enumerate(["Gumo", "klaut", "heimlich", "zwölf", "Goldmünzen", "BOOM", "weg!"])
    ]
    chunks = chunk_words(
        words,
        {"chunk_words": (2, 4), "max_lines": 2, "max_chars_per_line": 28, "standalone_words": ["BOOM"]},
    )
    texts = [" ".join(w["text"] for w in c) for c in chunks]
    assert "BOOM" in texts
    assert all(1 <= len(c) <= 4 for c in chunks)


def test_wrap_max_chars() -> None:
    lines = wrap(["Willkommen", "zurück", "bei", "Verprügelt", "mit", "Drachen"], max_chars=18)
    assert all(len(line) <= 18 for line in lines)


def test_build_caption_chunks_and_srt() -> None:
    line = ClipLine(
        line_id="L001",
        speaker_id="SPEAKER_01",
        role="Faruk",
        text="Wo ist der Drache?",
        start=5.0,
        end=7.0,
        words=[
            WordTiming("Wo", 5.0, 5.4),
            WordTiming("ist", 5.4, 5.8),
            WordTiming("der", 5.8, 6.2),
            WordTiming("Drache?", 6.2, 7.0),
        ],
    )
    chunks = build_caption_chunks([line], rebase_to_zero=True)
    assert len(chunks) >= 1
    assert chunks[0].start == 0.0
    srt = chunks_to_srt(chunks)
    assert "00:00:00,000 -->" in srt
    assert "Drache?" in srt
