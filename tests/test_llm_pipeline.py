"""Tests for mocked LLM role tagging, clip/cold-open/visual_cues scoring, chunking, and pipeline."""
from __future__ import annotations

import json
from pathlib import Path

from podclip.config import PodclipConfig
from podclip.llm import LLMClient, chunk_transcript, parse_visual_cues
from podclip.pipeline import AnalysisResult, analyze_episode
from podclip.transcribe import MockTranscriptionBackend, TranscriptSegment


def _mock_llm_transport(system_prompt: str, user_prompt: str) -> str:
    if "Tagge jede segment_id" in user_prompt:
        return json.dumps(
            {
                "roles": {
                    "seg_0001": "Erzähler",
                    "seg_0002": "OOC",
                    "seg_0003": "Faruk",
                    "seg_0004": "Gumo",
                    "seg_0005": "NPC:Wirt",
                    "seg_0006": "Gumo",
                }
            }
        )
    return json.dumps(
        {
            "clips": [
                {
                    "title": "Gumo der Finanzprüfer",
                    "score": 9.3,
                    "reason": "Sofortiger Lacher durch Cold-Open",
                    "segment_ids": ["seg_0002", "seg_0003", "seg_0004", "seg_0005"],
                    "cold_open": {
                        "segment_ids": ["seg_0006"],
                        "reason": "2.6s Punchline als Hook vorweg",
                    },
                    "visual_cues": [
                        {"start": 9.1, "end": 12.2, "type": "callout_card", "text": "12 Goldmünzen"},
                        {"start": 15.2, "end": 17.8, "type": "punch_zoom", "intensity": 0.13},
                        {"start": 5.8, "end": 8.9, "type": "broll_query", "query": "fantasy tavern door kick"},
                        {"start": 1.0, "end": 2.0, "type": "invalid_type_ignored"},
                    ],
                    "tags": ["dnd", "vmd"],
                    "caption_copy": "Vertrau niemals einem Goblin.",
                }
            ]
        }
    )


def test_chunk_transcript_with_overlap() -> None:
    segs = [
        TranscriptSegment(segment_id=f"seg_{i:04d}", start=float(i), end=float(i + 1), text="A" * 100)
        for i in range(12)
    ]
    chunks = chunk_transcript(segs, max_chars=500, overlap_segments=2)
    assert len(chunks) >= 3
    # Verify overlap between chunk 0 and chunk 1
    ids_0 = {s.segment_id for s in chunks[0].segments}
    ids_1 = {s.segment_id for s in chunks[1].segments}
    assert len(ids_0 & ids_1) == 2


def test_parse_visual_cues_filters_invalid_entries() -> None:
    cues = parse_visual_cues(
        [
            {"start": 1.0, "end": 2.0, "type": "punch_zoom", "intensity": 0.15},
            {"start": 3.0, "end": 4.0, "type": "unknown_cue"},
            {"start": 5.0, "end": 6.0, "type": "callout_card", "text": "NAT 20"},
        ]
    )
    assert len(cues) == 2
    assert cues[0].intensity == 0.15
    assert cues[1].text == "NAT 20"


def test_analyze_episode_pipeline_with_mocked_llm(synthetic_wav: Path, tmp_path: Path) -> None:
    cfg = PodclipConfig()
    cfg.voices.db_dir = str(tmp_path / "voices")
    llm = LLMClient(cfg.llm, transport=_mock_llm_transport)

    manifest = analyze_episode(
        str(synthetic_wav),
        cfg,
        episode_id="vmd_test",
        title="VMD Testfolge",
        backend=MockTranscriptionBackend(),
        llm_client=llm,
    )

    assert manifest.source.episode_id == "vmd_test"
    assert len(manifest.clips) == 1
    clip = manifest.clips[0]
    assert clip.cold_open is not None
    assert clip.cold_open.lines[0].role == "Gumo"
    assert any(ln.role == "OOC" for ln in clip.lines)
    assert any(ln.role == "NPC:Wirt" for ln in clip.lines)
    assert len(clip.visual_cues) == 3


def test_analyze_episode_returns_segments_for_transcript_save(synthetic_wav: Path, tmp_path: Path) -> None:
    """Test that analyze_episode can return segments for saving full_transcript.json."""
    cfg = PodclipConfig()
    cfg.voices.db_dir = str(tmp_path / "voices")
    llm = LLMClient(cfg.llm, transport=_mock_llm_transport)

    result = analyze_episode(
        str(synthetic_wav),
        cfg,
        episode_id="vmd_test",
        title="VMD Testfolge",
        backend=MockTranscriptionBackend(),
        llm_client=llm,
        return_segments=True,
    )

    assert isinstance(result, AnalysisResult)
    assert result.manifest is not None
    assert result.segments is not None
    assert len(result.segments) > 0
    assert result.segments[0].segment_id == "seg_0001"
    assert result.segments[0].text
    assert len(result.manifest.clips) == 1
