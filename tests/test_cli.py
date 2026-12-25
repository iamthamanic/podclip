"""CLI smoke tests for podclip subcommands including speaker/character bindings."""
from __future__ import annotations

from pathlib import Path

from podclip.cli import main
from podclip.manifest import ClipCandidate, ClipLine, ClipManifest, MediaSource, VisualCue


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
