"""Tests for StoryPipe safe-zone overlays, 100% subtitle coverage backfill, and chest-height ASS captions."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from podclip.config import LLMConfig, PodclipConfig
from podclip.exporters.video_clip import (
    VideoClipExporter,
    _build_segment_aligned_captions,
    _resolve_clip_segments,
    backfill_segment_lines,
    chunks_to_ass,
)
from podclip.llm import LLMClient
from podclip.manifest import (
    ClipCandidate,
    ClipLine,
    ClipManifest,
    ClipSegment,
    ColdOpen,
    MediaSource,
    WordTiming,
)
from podclip.overlays import (
    SafeZone,
    build_speaker_badge_specs,
    render_hook_card_png,
    render_speaker_badge_png,
    resolve_hook_caption_text,
)
from podclip.transcribe import TranscriptSegment


def test_safe_zone_defaults_match_storypipe_mask_and_scale() -> None:
    sz = SafeZone()
    assert (sz.left, sz.top, sz.right, sz.bottom) == (90, 280, 890, 1248)
    assert sz.center_x == 540
    assert sz.max_centered_width == 680
    assert sz.margin_right == 190
    assert sz.margin_bottom == 672

    half = sz.scaled(540, 960)
    assert (half.left, half.top, half.right, half.bottom) == (45, 140, 445, 624)


def test_llm_score_clips_expands_continuous_span_for_100_percent_word_coverage() -> None:
    """When the LLM omits intermediate segment_ids, score_clips must include all segments in [start, end]."""
    segs = [
        TranscriptSegment("seg_0001", 10.0, 12.0, "Erster Satz.", "SPEAKER_00", [WordTiming("Erster", 10.0, 11.0), WordTiming("Satz.", 11.0, 12.0)]),
        TranscriptSegment("seg_0002", 12.5, 14.0, "Zwischensatz der fehlte.", "SPEAKER_00", [WordTiming("Zwischensatz", 12.5, 13.0), WordTiming("der", 13.0, 13.5), WordTiming("fehlte.", 13.5, 14.0)]),
        TranscriptSegment("seg_0003", 14.5, 16.0, "Letzter Satz.", "SPEAKER_00", [WordTiming("Letzter", 14.5, 15.2), WordTiming("Satz.", 15.2, 16.0)]),
    ]

    def _sparse_transport(_sys: str, _user: str) -> str:
        return json.dumps({
            "clips": [{
                "title": "Test",
                "score": 9.0,
                "reason": "Test",
                "segment_ids": ["seg_0001", "seg_0003"],  # intentionally omits seg_0002!
            }]
        })

    client = LLMClient(LLMConfig(), transport=_sparse_transport)
    clips = client.score_clips(segs, {}, episode_title="Ep 1")
    assert len(clips) == 1
    texts = [ln.text for ln in clips[0].lines]
    assert texts == ["Erster Satz.", "Zwischensatz der fehlte.", "Letzter Satz."]


def test_backfill_segment_lines_recovers_missing_transcript_segments() -> None:
    seg = ClipSegment(start=10.0, end=20.0, kind="main")
    existing = [
        ClipLine(line_id="L1", speaker_id="jonas", speaker_name="Jonas Imam", character="Game Master", text="Start.", start=10.0, end=12.0),
        ClipLine(line_id="L2", speaker_id="ivan", speaker_name="Ivan Thieme", character="Gumo", text="Ende.", start=18.0, end=20.0),
    ]
    full_transcript = [
        {"segment_id": "s1", "start": 10.0, "end": 12.0, "text": "Start.", "speaker_id": "SPEAKER_00", "words": [{"word": "Start.", "start": 10.0, "end": 12.0}]},
        {"segment_id": "s2", "start": 13.0, "end": 16.0, "text": "Fehlender Mittelteil hier.", "speaker_id": "SPEAKER_00", "words": [
            {"word": "Fehlender", "start": 13.0, "end": 14.0},
            {"word": "Mittelteil", "start": 14.0, "end": 15.0},
            {"word": "hier.", "start": 15.0, "end": 16.0},
        ]},
        {"segment_id": "s3", "start": 18.0, "end": 20.0, "text": "Ende.", "speaker_id": "SPEAKER_00", "words": [{"word": "Ende.", "start": 18.0, "end": 20.0}]},
    ]
    merged = backfill_segment_lines(existing, seg, full_transcript, clip_id="clip_001", is_cold_open=False)
    assert [ln.text for ln in merged] == ["Start.", "Fehlender Mittelteil hier.", "Ende."]
    # Existing speaker metadata is preserved
    assert merged[0].speaker_name == "Jonas Imam"
    assert merged[2].speaker_name == "Ivan Thieme"


def test_hook_caption_and_speaker_badges_respect_safe_zone_and_time_separation(tmp_path: Path) -> None:
    sz = SafeZone()
    clip = ClipCandidate(
        clip_id="clip_01",
        title="Fallback Title",
        score=9.5,
        reason="Funny",
        cold_open=ColdOpen(
            start=50.0,
            end=52.0,
            reason="Hook",
            lines=[
                ClipLine(line_id="CO1", speaker_id="ivan", speaker_name="Ivan Thieme", character="Gumo der Barbar", text="Helikopter.", start=50.0, end=52.0, is_cold_open=True)
            ],
        ),
        segments=[
            ClipSegment(start=50.0, end=52.0, kind="cold_open"),
            ClipSegment(start=10.0, end=22.0, kind="main"),
        ],
        lines=[
            ClipLine(line_id="L1", speaker_id="ivan", speaker_name="Ivan Thieme", character="Gumo der Barbar", text="Ich hab einen Spruch.", start=10.0, end=14.0),
            ClipLine(line_id="L2", speaker_id="jonas", speaker_name="Jonas Imam", character="Game Master", text="Das ist ein Performancewurf.", start=14.5, end=19.0),
            ClipLine(line_id="L3", speaker_id="SPEAKER_00", text="Unmapped line.", start=19.5, end=21.0),
        ],
        metadata={"caption_copy": "Wenn dein einziger Spell Nacktheit ist 💀 #dnd #vmd"},
    )

    hook = resolve_hook_caption_text(clip)
    assert "#dnd" not in hook and "💀" not in hook
    assert hook == "Wenn dein einziger Spell Nacktheit ist"

    hx, hy, hw, hh = render_hook_card_png(hook, tmp_path / "hook.png", sz)
    assert (tmp_path / "hook.png").is_file()
    assert Image.open(tmp_path / "hook.png").size == (hw, hh)
    # Dead-center on x=540 and strictly clear of left (90) & right (890) deadzones
    assert abs((hx + hw // 2) - 540) <= 1
    assert hx + 22 >= sz.left and hx + hw - 22 <= sz.right

    badges = build_speaker_badge_specs(clip, _resolve_clip_segments(clip), start_after_seconds=3.75)
    # Unmapped SPEAKER_00 is skipped; all badges start after hook_end_time (3.75s)
    assert len(badges) == 2
    assert all(b.start >= 3.75 for b in badges)
    assert badges[0].role_label == "GUMO DER BARBAR"
    assert badges[0].primary_text == "Ivan Thieme"
    assert badges[1].role_label == "GAME MASTER"
    assert badges[1].primary_text == "Jonas Imam"

    bx, by, bw, bh = render_speaker_badge_png(
        badges[1].role_label, badges[1].primary_text, badges[1].accent_hex, tmp_path / "badge.png", sz, text_hex=badges[1].text_hex
    )
    assert (tmp_path / "badge.png").is_file()
    assert abs((bx + bw // 2) - 540) <= 1
    assert bx + 20 >= sz.left and bx + bw - 20 <= sz.right


def test_chunks_to_ass_positions_at_chest_height_inside_safe_zone_with_word_highlight() -> None:
    clip = ClipCandidate(
        clip_id="c1",
        title="Test",
        score=9.0,
        reason="Test",
        segments=[ClipSegment(start=0.0, end=2.0, kind="main")],
        lines=[
            ClipLine(
                line_id="L1",
                speaker_id="ivan",
                text="Das ist ein Test.",
                start=0.0,
                end=2.0,
                words=[
                    WordTiming("Das", 0.0, 0.5),
                    WordTiming("ist", 0.5, 1.0),
                    WordTiming("ein", 1.0, 1.5),
                    WordTiming("Test.", 1.5, 2.0),
                ],
            )
        ],
    )
    chunks = _build_segment_aligned_captions(clip, _resolve_clip_segments(clip), {"max_chars_per_line": 24, "max_lines": 2})
    ass = chunks_to_ass(chunks, width=1080, height=1920, safe_zone=SafeZone(), subtitle_y_ratio=0.643, word_highlight=True)
    # Dead-center anchored at x=540 and chest height y=1235 (strictly above 1248 bottom deadzone)
    assert "\\an2\\pos(540,1235)" in ass
    # Active-word vibrant gold highlight tag present
    assert "\\c&H0033E0FF&" in ass
    # Every single word appears in the ASS script
    for w in ("Das", "ist", "ein", "Test."):
        assert w in ass


def test_speaker_badges_disabled_by_default() -> None:
    from podclip.config import PodclipConfig

    assert PodclipConfig().video_clip.show_speaker_badge is False
    assert PodclipConfig().video_clip.show_hook_caption is True
