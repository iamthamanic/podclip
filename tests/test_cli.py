"""CLI smoke tests for podclip subcommands including speaker/character bindings."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from podclip.cli import (
    YouTubePlaylistStateStore,
    _save_full_transcript,
    build_parser,
    main,
)
from podclip.manifest import ClipCandidate, ClipLine, ClipManifest, MediaSource, VisualCue
from podclip.transcribe import TranscriptSegment
from podclip.manifest import WordTiming


def test_cli_voice_enroll_bind_and_list(synthetic_wav: Path, tmp_path: Path, capsys) -> None:
    db_dir = tmp_path / "voices"
    rc = main(
        [
            "voice",
            "--db-dir",
            str(db_dir),
            "enroll",
            "--speaker-name",
            "Max",
            "--speaker-id",
            "max",
            "--campaign",
            "vmd-k1",
            "--character",
            "Faruk",
            "--audio",
            str(synthetic_wav),
        ]
    )
    assert rc == 0
    rc_bind = main(
        [
            "voice",
            "--db-dir",
            str(db_dir),
            "bind",
            "--speaker-id",
            "max",
            "--campaign",
            "vmd-k2",
            "--character",
            "Borum",
        ]
    )
    assert rc_bind == 0
    rc_list = main(["voice", "--db-dir", str(db_dir), "list"])
    assert rc_list == 0
    out = capsys.readouterr().out
    assert "Max" in out
    assert "vmd-k1=Faruk" in out
    assert "vmd-k2=Borum" in out


def test_cli_sheet_csv_and_export(synthetic_wav: Path, tmp_path: Path) -> None:
    manifest_path = tmp_path / "clip_manifest.json"
    manifest = ClipManifest(
        source=MediaSource(
            kind="audio",
            episode_id="ep_cli",
            title="CLI Test",
            duration=20.0,
            language="de",
            campaign_id="vmd-k1",
        ),
        campaign_id="vmd-k1",
        cast_map={"max": {"speaker_name": "Max", "character": "Faruk"}},
        clips=[
            ClipCandidate(
                clip_id="clip_001",
                title="CLI Clip",
                score=9.0,
                reason="Test",
                status="candidate",
                lines=[
                    ClipLine(
                        line_id="L001",
                        speaker_id="max",
                        speaker_name="Max",
                        character="Faruk",
                        role="Faruk",
                        text="Hallo Drache!",
                        start=1.0,
                        end=3.0,
                    )
                ],
                visual_cues=[VisualCue(start=1.0, end=2.0, type="punch_zoom", intensity=0.11)],
            )
        ],
    )
    manifest.save(manifest_path)

    csv_path = tmp_path / "review.csv"
    assert main(["sheet", "export-csv", "--manifest", str(manifest_path), "--csv", str(csv_path)]) == 0
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "campaign_id" in csv_text
    assert "speaker_name" in csv_text
    assert "character" in csv_text
    csv_path.write_text(csv_text.replace(",candidate,", ",Go,"), encoding="utf-8")
    assert main(["sheet", "import-csv", "--manifest", str(manifest_path), "--csv", str(csv_path)]) == 0

    sp_out = tmp_path / "out_storypipe"
    assert (
        main(
            [
                "export",
                "--manifest",
                str(manifest_path),
                "--media",
                str(synthetic_wav),
                "--mode",
                "storypipe",
                "--only-approved",
                "--out",
                str(sp_out),
            ]
        )
        == 0
    )
    assert (sp_out / "ep_cli_clip_001" / "episode.plan.json").is_file()

    sp_ss_out = tmp_path / "out_storypipe_splitscreen"
    assert (
        main(
            [
                "export",
                "--manifest",
                str(manifest_path),
                "--media",
                str(synthetic_wav),
                "--mode",
                "storypipe",
                "--storypipe-mode",
                "splitscreen",
                "--only-approved",
                "--out",
                str(sp_ss_out),
            ]
        )
        == 0
    )
    assert (sp_ss_out / "ep_cli_clip_001" / "episode.plan.json").is_file()
    assert (sp_ss_out / "ep_cli_clip_001" / "splitscreen_project_scaffold.json").is_file()

    vc_out = tmp_path / "out_video"
    assert (
        main(
            [
                "export",
                "--manifest",
                str(manifest_path),
                "--mode",
                "video_clip",
                "--only-approved",
                "--out",
                str(vc_out),
            ]
        )
        == 0
    )
    assert (vc_out / "ep_cli_clip_001" / "video_clip_plan.json").is_file()


def test_cli_parser_accepts_youtube_video_args() -> None:
    """Test that CLI parser accepts new YouTube video download arguments."""
    parser = build_parser()
    args = parser.parse_args([
        "analyze",
        "--input", "https://www.youtube.com/watch?v=abc123",
        "--out", "/tmp/out/clip_manifest.json",
        "--youtube-video",
        "--youtube-resolution", "1080",
        "--keep-media",
        "--keep-media-dir", "/tmp/media",
    ])
    assert args.youtube_video is True
    assert args.youtube_resolution == "1080"
    assert args.keep_media is True
    assert args.keep_media_dir == "/tmp/media"


def test_cli_parser_accepts_youtube_batch_args() -> None:
    """Test that CLI parser accepts YouTube batch processing arguments."""
    parser = build_parser()
    args = parser.parse_args([
        "youtube-batch",
        "--playlist", "https://www.youtube.com/playlist?list=PLxyz",
        "--out-dir", "/tmp/out",
        "--youtube-video",
        "--youtube-resolution", "720",
        "--include-filter", "Episode.*",
        "--exclude-filter", "Trailer|Bonus",
        "--export-mode", "video_clip",
        "--render",
        "--cleanup-after",
        "--limit", "10",
    ])
    assert args.playlist == "https://www.youtube.com/playlist?list=PLxyz"
    assert args.youtube_video is True
    assert args.youtube_resolution == "720"
    assert args.include_filter == "Episode.*"
    assert args.exclude_filter == "Trailer|Bonus"
    assert args.export_mode == "video_clip"
    assert args.render is True
    assert args.cleanup_after is True
    assert args.limit == 10


def test_youtube_playlist_state_store(tmp_path: Path) -> None:
    """Test YouTubePlaylistStateStore for video ID deduplication."""
    state_file = tmp_path / "yt_state.json"
    store = YouTubePlaylistStateStore(state_file)

    assert not store.is_processed("video_001")
    assert not store.is_processed("video_002")

    store.mark_processed("video_001")
    assert store.is_processed("video_001")
    assert not store.is_processed("video_002")

    store.mark_processed("video_002")
    assert store.is_processed("video_001")
    assert store.is_processed("video_002")

    store2 = YouTubePlaylistStateStore(state_file)
    assert store2.is_processed("video_001")
    assert store2.is_processed("video_002")

    data = json.loads(state_file.read_text())
    assert "video_001" in data["processed_video_ids"]
    assert "video_002" in data["processed_video_ids"]


def test_save_full_transcript(tmp_path: Path) -> None:
    """Test full_transcript.json is saved in the correct format for enrich-scenes."""
    segments = [
        TranscriptSegment(
            segment_id="seg_0001",
            start=0.0,
            end=4.0,
            text="Hello world",
            speaker_id="SPEAKER_00",
            words=[
                WordTiming(word="Hello", start=0.0, end=1.5),
                WordTiming(word="world", start=1.6, end=4.0),
            ],
        ),
        TranscriptSegment(
            segment_id="seg_0002",
            start=4.5,
            end=8.0,
            text="Testing transcript save",
            speaker_id="SPEAKER_01",
            words=[
                WordTiming(word="Testing", start=4.5, end=5.5),
                WordTiming(word="transcript", start=5.6, end=6.5),
                WordTiming(word="save", start=6.6, end=8.0),
            ],
        ),
    ]

    transcript_path = tmp_path / "full_transcript.json"
    _save_full_transcript(segments, transcript_path)

    assert transcript_path.exists()
    data = json.loads(transcript_path.read_text())

    assert len(data) == 2
    assert data[0]["segment_id"] == "seg_0001"
    assert data[0]["start"] == 0.0
    assert data[0]["end"] == 4.0
    assert data[0]["text"] == "Hello world"
    assert data[0]["speaker_id"] == "SPEAKER_00"
    assert len(data[0]["words"]) == 2
    assert data[0]["words"][0]["word"] == "Hello"

    assert data[1]["segment_id"] == "seg_0002"
    assert data[1]["speaker_id"] == "SPEAKER_01"


def test_cli_analyze_parser_no_duplicate_apply_llm_args() -> None:
    """Test that analyze command no longer has duplicate _apply_llm_cli_args calls.

    This is a regression test for the bug where args.out_dir was used instead of args.out,
    causing an AttributeError crash in all LLM modes.
    """
    parser = build_parser()
    args = parser.parse_args([
        "analyze",
        "--input", "/path/to/file.wav",
        "--out", "/tmp/out/clip_manifest.json",
        "--llm-mode", "agent",
    ])
    assert args.out == "/tmp/out/clip_manifest.json"
    assert not hasattr(args, "out_dir"), "analyze should use --out, not --out-dir"
