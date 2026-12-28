"""Podclip command-line interface."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .agent_handoff import AgentTasksPendingError, AgentTaskStore, format_agent_status
from .config import PodclipConfig, load_config, parse_cast_overrides
from .exporters import get_exporter
from .ingest import EpisodeStateStore, fetch_rss_episodes, is_youtube_url, list_youtube_playlist
from .manifest import ClipManifest, apply_review_csv, export_review_csv
from .pipeline import AnalysisResult, analyze_episode, enrich_clips_scene_context
from .series_repo import apply_series_repo
from .transcribe import TranscriptSegment
from .manifest import WordTiming
from .sheets import pull_approvals_from_sheet, push_manifest_to_sheet
from .voices import VoiceDB
from .webhook import notify_webhook


def _save_full_transcript(
    segments: list[TranscriptSegment],
    out_path: Path,
) -> Path:
    """Save transcript segments to full_transcript.json for enrich-scenes compatibility."""
    data = [
        {
            "segment_id": s.segment_id,
            "start": s.start,
            "end": s.end,
            "text": s.text,
            "speaker_id": s.speaker_id,
            "words": [{"word": w.word, "start": w.start, "end": w.end} for w in s.words],
        }
        for s in segments
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def _apply_llm_cli_args(
    cfg: PodclipConfig,
    args: argparse.Namespace,
    *,
    default_agent_dir: Path | None = None,
) -> None:
    if getattr(args, "model", None):
        cfg.llm.model = args.model
    if getattr(args, "llm_mode", None):
        cfg.llm.mode = args.llm_mode
    if getattr(args, "llm_cli_cmd", None):
        cfg.llm.cli_command = args.llm_cli_cmd
    if getattr(args, "agent_dir", None):
        cfg.llm.agent_dir = args.agent_dir
    if cfg.llm.mode == "agent" and not cfg.llm.agent_dir and default_agent_dir is not None:
        cfg.llm.agent_dir = str(default_agent_dir)


def _add_llm_mode_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--llm-mode",
        choices=["api", "agent", "cli"],
        default=None,
        help="LLM execution mode: 'api' (HTTP API), 'agent' (file handoff for IDE agents), or 'cli' (local CLI subprocess)",
    )
    parser.add_argument(
        "--llm-cli-cmd",
        default=None,
        help="Command template for --llm-mode cli (supports {model} and {prompt_file}, e.g. 'gemini -m {model}')",
    )
    parser.add_argument(
        "--agent-dir",
        default=None,
        help="Directory for --llm-mode agent prompt/response handoff files (defaults to <output_dir>/agent_tasks)",
    )


def _cmd_analyze(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.backend:
        cfg.transcribe.backend = args.backend
    _apply_llm_cli_args(cfg, args, default_agent_dir=Path(args.out).resolve().parent / "agent_tasks")
    if args.cache_dir:
        cfg.cache_dir = args.cache_dir
    if args.no_prefilter:
        cfg.prefilter.enabled = False
    if getattr(args, "no_scene_context", False):
        cfg.storypipe.scene_context_enabled = False
    if getattr(args, "scene_context_top_n", None) is not None:
        cfg.storypipe.scene_context_top_n = int(args.scene_context_top_n)
    if getattr(args, "series_repo", None):
        apply_series_repo(cfg, args.series_repo)

    overrides = parse_cast_overrides(args.cast_override)

    target = args.input
    from_rss = False
    feed_url = None
    guid = None
    published_at = None
    ep_id = args.episode_id
    title = args.title

    if args.rss:
        episodes = fetch_rss_episodes(args.rss)
        if not episodes:
            print("No episodes found in RSS feed.", file=sys.stderr)
            return 1
        ep = episodes[0]
        target = ep.media_url
        from_rss = True
        feed_url = args.rss
        guid = ep.guid
        published_at = ep.published_at
        ep_id = ep_id or ep.episode_id
        title = title or ep.title

    if not target:
        print("Either --input or --rss must be provided.", file=sys.stderr)
        return 2

    youtube_video = getattr(args, "youtube_video", False)
    youtube_resolution = getattr(args, "youtube_resolution", "720") or "720"
    keep_media = getattr(args, "keep_media", False)
    keep_media_dir = getattr(args, "keep_media_dir", None)

    result = analyze_episode(
        target,
        cfg,
        episode_id=ep_id,
        title=title,
        campaign_id=args.campaign,
        cast_overrides=overrides,
        podcast_mode=args.podcast_mode,
        from_rss=from_rss,
        feed_url=feed_url,
        guid=guid,
        published_at=published_at,
        unknown_samples_dir=args.samples_dir,
        youtube_video=youtube_video,
        youtube_resolution=youtube_resolution,
        keep_media=keep_media,
        keep_media_dir=keep_media_dir,
        return_segments=True,
    )
    assert isinstance(result, AnalysisResult)
    manifest = result.manifest
    segments = result.segments

    out_path = manifest.save(args.out)
    print(f"Saved clip manifest ({len(manifest.clips)} clips) -> {out_path}")

    transcript_path = Path(args.out).resolve().parent / "full_transcript.json"
    _save_full_transcript(segments, transcript_path)
    print(f"Saved full transcript ({len(segments)} segments) -> {transcript_path}")
    return 0


def _cmd_backfill(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.backend:
        cfg.transcribe.backend = args.backend
    if args.cache_dir:
        cfg.cache_dir = args.cache_dir
    if args.no_prefilter:
        cfg.prefilter.enabled = False
    if getattr(args, "series_repo", None):
        apply_series_repo(cfg, args.series_repo)

    overrides = parse_cast_overrides(args.cast_override)
    rss_url = args.rss or cfg.rss_url
    if not rss_url:
        print("RSS feed URL is required (--rss or podcast.rss_url in config).", file=sys.stderr)
        return 2

    state = EpisodeStateStore(args.state_file)
    episodes = fetch_rss_episodes(rss_url)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_agent_dir = Path(cfg.llm.agent_dir) if cfg.llm.agent_dir else (out_dir.resolve() / "agent_tasks")
    processed = 0
    for ep in episodes:
        if args.limit and processed >= args.limit:
            break
        if not args.force and state.is_processed(ep.guid):
            continue
        manifest = analyze_episode(
            ep.media_url,
            cfg,
            episode_id=ep.episode_id,
            title=ep.title,
            campaign_id=args.campaign,
            cast_overrides=overrides,
            podcast_mode=args.podcast_mode,
            from_rss=True,
            feed_url=rss_url,
            guid=ep.guid,
            published_at=ep.published_at,
            agent_dir=(base_agent_dir / ep.episode_id) if cfg.llm.mode == "agent" else None,
        )
        out_path = manifest.save(out_dir / f"{ep.episode_id}.clip_manifest.json")
        state.mark_processed(ep.guid)
        processed += 1
        print(f"[{processed}] {ep.episode_id}: {len(manifest.clips)} clips -> {out_path}")

    print(f"Backfill complete. Processed {processed} episode(s).")
    return 0


class YouTubePlaylistStateStore:
    """Tracks processed YouTube video IDs for playlist batch deduplication."""

    def __init__(self, path: str | Path = ".podclip_yt_state.json") -> None:
        self.path = Path(path)
        self._processed: set[str] = set()
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._processed = set(data.get("processed_video_ids", []))

    def is_processed(self, video_id: str) -> bool:
        return video_id in self._processed

    def mark_processed(self, video_id: str) -> None:
        self._processed.add(video_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"processed_video_ids": sorted(self._processed)}, indent=2) + "\n",
            encoding="utf-8",
        )


def _cmd_youtube_batch(args: argparse.Namespace) -> int:
    """Process a YouTube playlist (or list of video URLs) in batch mode."""
    cfg = load_config(args.config)
    if args.backend:
        cfg.transcribe.backend = args.backend
    _apply_llm_cli_args(cfg, args, default_agent_dir=Path(args.out_dir).resolve() / "agent_tasks")
    if args.cache_dir:
        cfg.cache_dir = args.cache_dir
    if args.no_prefilter:
        cfg.prefilter.enabled = False
    if getattr(args, "series_repo", None):
        apply_series_repo(cfg, args.series_repo)
    
    # Apply fast mode / high-throughput options
    fast_youtube = getattr(args, "fast_youtube", False)
    transcript_source = getattr(args, "transcript_source", "auto")
    
    if fast_youtube:
        # Enable all fast mode optimizations
        cfg.fast_mode.transcript_source = "auto"
        cfg.fast_mode.section_download = True
        cfg.fast_mode.whisper_clips_only = True
    elif transcript_source:
        cfg.fast_mode.transcript_source = transcript_source
    
    if getattr(args, "discovery_workers", None) is not None:
        cfg.fast_mode.discovery_workers = args.discovery_workers
    if getattr(args, "download_workers", None) is not None:
        cfg.fast_mode.download_workers = args.download_workers
    if getattr(args, "render_workers", None) is not None:
        cfg.fast_mode.render_workers = args.render_workers
        cfg.video_clip.render_workers = args.render_workers
    if getattr(args, "llm_concurrency", None) is not None:
        cfg.fast_mode.llm_concurrency = args.llm_concurrency
    if getattr(args, "video_encoder", None):
        cfg.video_clip.video_encoder = args.video_encoder
    if getattr(args, "crop_mode", None):
        cfg.video_clip.crop_mode = args.crop_mode
    if getattr(args, "frame_stride", None) is not None:
        cfg.video_clip.frame_stride = args.frame_stride

    overrides = parse_cast_overrides(args.cast_override)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    state = YouTubePlaylistStateStore(args.state_file)
    base_agent_dir = Path(cfg.llm.agent_dir) if cfg.llm.agent_dir else (out_dir.resolve() / "agent_tasks")

    if args.playlist:
        print(f"Enumerating YouTube playlist: {args.playlist}")
        try:
            entries = list_youtube_playlist(
                args.playlist,
                include_filter=args.include_filter,
                exclude_filter=args.exclude_filter,
            )
        except Exception as e:
            print(f"Failed to enumerate playlist: {e}", file=sys.stderr)
            return 1
        print(f"Found {len(entries)} video(s) after deduplication and filtering.")
    elif args.urls:
        entries = [{"id": url.split("v=")[-1].split("&")[0], "title": "", "url": url} for url in args.urls]
    else:
        print("Either --playlist or --urls must be provided.", file=sys.stderr)
        return 2

    youtube_video = getattr(args, "youtube_video", False)
    youtube_resolution = getattr(args, "youtube_resolution", "720") or "720"
    cleanup_after = getattr(args, "cleanup_after", False)
    export_mode = getattr(args, "export_mode", None)
    render = getattr(args, "render", False)

    processed = 0
    failed = 0
    skipped = 0

    for idx, entry in enumerate(entries, start=1):
        video_id = entry["id"]
        video_url = entry["url"]
        video_title = entry["title"] or video_id

        if args.limit and processed >= args.limit:
            print(f"Reached limit of {args.limit} processed videos.")
            break

        if not args.force and state.is_processed(video_id):
            skipped += 1
            print(f"[{idx}/{len(entries)}] Skipping already processed: {video_title}")
            continue

        print(f"\n[{idx}/{len(entries)}] Processing: {video_title}")
        print(f"  URL: {video_url}")

        keep_media_dir = out_dir / "media" if youtube_video else None

        try:
            result = analyze_episode(
                video_url,
                cfg,
                episode_id=video_id,
                title=video_title,
                campaign_id=args.campaign,
                cast_overrides=overrides,
                podcast_mode=args.podcast_mode,
                youtube_video=youtube_video,
                youtube_resolution=youtube_resolution,
                keep_media=youtube_video,
                keep_media_dir=keep_media_dir,
                agent_dir=(base_agent_dir / video_id) if cfg.llm.mode == "agent" else None,
                return_segments=True,
            )
            assert isinstance(result, AnalysisResult)
            manifest = result.manifest
            segments = result.segments

            ep_out_dir = out_dir / video_id
            ep_out_dir.mkdir(parents=True, exist_ok=True)

            manifest_path = manifest.save(ep_out_dir / "clip_manifest.json")
            transcript_path = _save_full_transcript(segments, ep_out_dir / "full_transcript.json")
            print(f"  Saved manifest: {manifest_path}")
            print(f"  Saved transcript: {transcript_path}")

            if export_mode and manifest.clips:
                media_path = Path(manifest.source.media_path) if manifest.source.media_path else None
                if media_path and media_path.is_file():
                    exporter = get_exporter(export_mode)
                    export_out = ep_out_dir / "export"
                    export_result = exporter.export(
                        manifest,
                        media_path,
                        export_out,
                        config=cfg,
                        render=render,
                    )
                    print(f"  Exported {len(export_result.exported_clips)} clip(s) -> {export_result.out_dir}")

                    if cleanup_after and media_path.is_file():
                        media_path.unlink()
                        print(f"  Cleaned up source media: {media_path}")

            state.mark_processed(video_id)
            processed += 1
            print(f"  Done ({len(manifest.clips)} clips, score range: {min((c.score for c in manifest.clips), default=0):.1f}-{max((c.score for c in manifest.clips), default=0):.1f})")

        except AgentTasksPendingError as e:
            print(f"  [agent-mode] Pending tasks for {video_id}: {len(e.pending_tasks)}", file=sys.stderr)
            raise
        except Exception as e:
            failed += 1
            print(f"  ERROR: {e}", file=sys.stderr)
            if args.stop_on_error:
                print("Stopping batch due to --stop-on-error.", file=sys.stderr)
                return 1
            continue

    print(f"\nYouTube batch complete: {processed} processed, {failed} failed, {skipped} skipped.")
    return 0 if failed == 0 else 1


def _cmd_enrich_scenes(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    target_manifest_path = Path(args.out or args.manifest).resolve()
    _apply_llm_cli_args(cfg, args, default_agent_dir=target_manifest_path.parent / "agent_tasks")
    manifest = ClipManifest.load(args.manifest)
    raw_segs = json.loads(Path(args.transcript).read_text(encoding="utf-8"))
    segments = [
        TranscriptSegment(
            segment_id=str(s["segment_id"]),
            start=float(s["start"]),
            end=float(s["end"]),
            text=str(s["text"]),
            speaker_id=str(s.get("speaker_id") or "SPEAKER_00"),
            words=[
                WordTiming(word=str(w["word"]), start=float(w["start"]), end=float(w["end"]))
                for w in (s.get("words") or [])
            ],
        )
        for s in raw_segs
    ]
    clip_ids = [c.strip() for c in args.clip_ids.split(",") if c.strip()] if args.clip_ids else None
    if getattr(args, "series_repo", None):
        apply_series_repo(cfg, args.series_repo)
    count = enrich_clips_scene_context(
        manifest.clips,
        segments,
        cfg,
        episode_title=manifest.source.title,
        top_n=args.top_n,
        clip_ids=clip_ids,
        overwrite=args.overwrite,
    )
    out_path = manifest.save(args.out or args.manifest)
    print(f"Enriched {count} clip(s) with GM scene context -> {out_path}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if getattr(args, "storypipe_mode", None):
        cfg.storypipe.mode = args.storypipe_mode
    if getattr(args, "series_repo", None):
        apply_series_repo(cfg, args.series_repo)
    
    # Apply fast mode / hardware encoding options
    if getattr(args, "video_encoder", None):
        cfg.video_clip.video_encoder = args.video_encoder
    if getattr(args, "render_workers", None) is not None:
        cfg.video_clip.render_workers = args.render_workers
    if getattr(args, "crop_mode", None):
        cfg.video_clip.crop_mode = args.crop_mode
    if getattr(args, "frame_stride", None) is not None:
        cfg.video_clip.frame_stride = args.frame_stride
    
    manifest = ClipManifest.load(args.manifest)
    exporter = get_exporter(args.mode)

    media_path = Path(args.media) if args.media else (
        Path(manifest.source.media_path) if manifest.source.media_path else None
    )
    clip_ids = [c.strip() for c in args.clip_ids.split(",") if c.strip()] if args.clip_ids else None

    result = exporter.export(
        manifest,
        media_path,
        Path(args.out),
        config=cfg,
        clip_ids=clip_ids,
        only_approved=args.only_approved,
        max_clips=args.max_clips,
        render=args.render,
        active_speaker=False if getattr(args, "no_active_speaker", False) else None,
    )
    print(f"Exported {len(result.exported_clips)} clip(s) via mode={result.mode} -> {result.out_dir}")

    webhook_url = args.webhook_url or cfg.webhook_url
    if webhook_url:
        wh_res = notify_webhook(
            webhook_url,
            {
                "mode": result.mode,
                "episode_id": manifest.source.episode_id,
                "campaign_id": manifest.campaign_id,
                "out_dir": str(result.out_dir),
                "exported_clips": result.exported_clips,
            },
        )
        print(f"Webhook notified: {wh_res}")
    return 0


def _cmd_voice(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    db = VoiceDB(args.db_dir or cfg.voices.db_dir)

    if args.voice_cmd == "enroll":
        prof = db.enroll(
            speaker_name=args.speaker_name,
            wav_path=args.audio,
            speaker_id=args.speaker_id,
            campaign_id=args.campaign,
            character=args.character,
            default_character=args.default_character,
            start=args.start,
            end=args.end,
        )
        print(
            f"Enrolled real speaker '{prof.speaker_name}' (id={prof.speaker_id}, "
            f"default_character={prof.default_character or prof.speaker_name}, "
            f"campaigns={prof.campaign_characters})"
        )
        return 0

    if args.voice_cmd == "bind":
        prof = db.bind_character(
            speaker_id=args.speaker_id,
            character=args.character,
            campaign_id=args.campaign,
        )
        scope = f"campaign '{args.campaign}'" if args.campaign else "default"
        print(f"Bound speaker '{prof.speaker_name}' ({prof.speaker_id}) -> '{args.character}' ({scope})")
        return 0

    if args.voice_cmd == "list":
        profiles = db.list_profiles()
        if not profiles:
            print("No voices enrolled.")
            return 0
        for p in profiles:
            camps = ", ".join(f"{k}={v}" for k, v in sorted(p.campaign_characters.items())) or "-"
            print(
                f"- {p.speaker_id}: {p.speaker_name} "
                f"(default={p.default_character or p.speaker_name}, campaigns=[{camps}], dim={len(p.embedding)})"
            )
        return 0

    return 2


def _cmd_sheet(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    manifest = ClipManifest.load(args.manifest)

    if args.sheet_cmd == "sync":
        if args.direction in {"push", "both"}:
            res = push_manifest_to_sheet(manifest, cfg.sheets)
            print(f"Pushed to Google Sheet: {json.dumps(res)}")
        if args.direction in {"pull", "both"}:
            updated = pull_approvals_from_sheet(manifest, cfg.sheets)
            manifest.save(args.manifest)
            print(f"Pulled from Google Sheet: updated {updated} clip(s).")
        return 0

    if args.sheet_cmd == "export-csv":
        out = export_review_csv(manifest, args.csv)
        print(f"Exported local review CSV -> {out}")
        return 0

    if args.sheet_cmd == "import-csv":
        updated = apply_review_csv(manifest, args.csv)
        manifest.save(args.manifest)
        print(f"Applied local review CSV: updated {updated} clip(s) in {args.manifest}")
        return 0

    return 2


def _cmd_agent_status(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    raw_dir = args.agent_dir_pos or args.agent_dir or cfg.llm.agent_dir
    if not raw_dir:
        print("Agent directory is required (pass positional <agent_dir> or --agent-dir).", file=sys.stderr)
        return 2
    store = AgentTaskStore(raw_dir)
    status = store.inspect_status()
    print(format_agent_status(status))
    return 0 if status["ready"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podclip",
        description="Podcast & video clip analyzer, Cold-Open scorer, and StoryPipe/9:16 exporter",
    )
    parser.add_argument("--config", default=None, help="Optional path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    # analyze
    p_an = sub.add_parser("analyze", help="Analyze a single episode (local file, URL, or RSS)")
    p_an.add_argument("--input", default=None, help="Local audio/video path, HTTP media URL, or YouTube URL")
    p_an.add_argument("--rss", default=None, help="Podcast RSS feed URL (picks latest item)")
    p_an.add_argument("--latest", action="store_true", help="Analyze the latest item from --rss")
    p_an.add_argument("--out", required=True, help="Output path for clip_manifest.json")
    p_an.add_argument("--episode-id", default=None, help="Override episode_id")
    p_an.add_argument("--title", default=None, help="Override episode title")
    p_an.add_argument("--campaign", default=None, help="Active campaign ID (e.g. vmd-k1, vmd-k2)")
    p_an.add_argument(
        "--cast-override",
        action="append",
        default=[],
        help="Per-episode character override in format speaker_id=Character (repeatable)",
    )
    p_an.add_argument(
        "--podcast-mode",
        choices=["roleplay", "talk"],
        default=None,
        help="Override podcast mode: 'roleplay' (DnD/RPG characters + OOC) or 'talk' (character == speaker_name)",
    )
    p_an.add_argument("--backend", default=None, help="Transcription backend: auto|mlx|faster-whisper|mock")
    p_an.add_argument("--model", default=None, help="Override LLM model")
    p_an.add_argument("--cache-dir", default=None, help="Optional local audio cache directory")
    p_an.add_argument("--samples-dir", default=None, help="Optional dir for unknown-speaker 5-10s WAV samples")
    p_an.add_argument("--no-prefilter", action="store_true", help="Disable local audio energy pre-filter")
    p_an.add_argument("--no-scene-context", action="store_true", help="Disable GM scene-context extraction for StoryPipe")
    p_an.add_argument("--scene-context-top-n", type=int, default=None, help="Number of top clips to enrich with GM scene context")
    p_an.add_argument("--series-repo", default=None, help="Path to StoryPipe series repo (or world_bible/) for cast/species/rigs/assets")
    p_an.add_argument(
        "--youtube-video",
        action="store_true",
        help="For YouTube URLs: download video instead of audio-only (for video_clip export)",
    )
    p_an.add_argument(
        "--youtube-resolution",
        default="720",
        help="For YouTube video download: target resolution height (default: 720)",
    )
    p_an.add_argument(
        "--keep-media",
        action="store_true",
        help="Keep the downloaded media file (instead of cleaning up after analysis)",
    )
    p_an.add_argument(
        "--keep-media-dir",
        default=None,
        help="Directory to store kept media files (defaults to output directory)",
    )
    _add_llm_mode_args(p_an)
    p_an.set_defaults(func=_cmd_analyze)

    # backfill
    p_bf = sub.add_parser("backfill", help="Batch-analyze episodes from an RSS feed with GUID deduplication")
    p_bf.add_argument("--rss", default=None, help="Podcast RSS feed URL")
    p_bf.add_argument("--out-dir", required=True, help="Directory for output clip_manifest.json files")
    p_bf.add_argument("--campaign", default=None, help="Active campaign ID for backfill episodes")
    p_bf.add_argument(
        "--cast-override",
        action="append",
        default=[],
        help="Character override in format speaker_id=Character (repeatable)",
    )
    p_bf.add_argument("--podcast-mode", choices=["roleplay", "talk"], default=None, help="Override podcast mode")
    p_bf.add_argument("--cache-dir", default=None, help="Optional local audio cache dir (Mac backfill)")
    p_bf.add_argument("--state-file", default=".podclip_state.json", help="GUID deduplication state file")
    p_bf.add_argument("--limit", type=int, default=0, help="Max number of new episodes to process (0 = all)")
    p_bf.add_argument("--force", action="store_true", help="Re-process already seen GUIDs")
    p_bf.add_argument("--backend", default=None, help="Transcription backend")
    p_bf.add_argument("--no-prefilter", action="store_true", help="Disable audio energy pre-filter")
    p_bf.add_argument("--model", default=None, help="Override LLM model")
    p_bf.add_argument("--series-repo", default=None, help="Path to StoryPipe series repo (or world_bible/) for cast/species/rigs/assets")
    _add_llm_mode_args(p_bf)
    p_bf.set_defaults(func=_cmd_backfill)

    # youtube-batch
    p_yt = sub.add_parser(
        "youtube-batch",
        help="Batch-process a YouTube playlist or list of video URLs with per-episode error handling",
    )
    p_yt.add_argument("--playlist", default=None, help="YouTube playlist URL")
    p_yt.add_argument(
        "--urls",
        nargs="+",
        default=None,
        help="List of YouTube video URLs (alternative to --playlist)",
    )
    p_yt.add_argument("--out-dir", required=True, help="Output directory for clip_manifest.json files")
    p_yt.add_argument("--campaign", default=None, help="Active campaign ID for batch episodes")
    p_yt.add_argument(
        "--cast-override",
        action="append",
        default=[],
        help="Character override in format speaker_id=Character (repeatable)",
    )
    p_yt.add_argument("--podcast-mode", choices=["roleplay", "talk"], default=None, help="Override podcast mode")
    p_yt.add_argument("--cache-dir", default=None, help="Optional local audio cache dir")
    p_yt.add_argument(
        "--state-file",
        default=".podclip_yt_state.json",
        help="Video ID deduplication state file",
    )
    p_yt.add_argument("--limit", type=int, default=0, help="Max number of new videos to process (0 = all)")
    p_yt.add_argument("--force", action="store_true", help="Re-process already seen video IDs")
    p_yt.add_argument("--backend", default=None, help="Transcription backend")
    p_yt.add_argument("--no-prefilter", action="store_true", help="Disable audio energy pre-filter")
    p_yt.add_argument("--model", default=None, help="Override LLM model")
    p_yt.add_argument(
        "--series-repo",
        default=None,
        help="Path to StoryPipe series repo (or world_bible/) for cast/species/rigs/assets",
    )
    p_yt.add_argument(
        "--include-filter",
        default=None,
        help="Regex pattern: only titles matching this are processed",
    )
    p_yt.add_argument(
        "--exclude-filter",
        default=None,
        help="Regex pattern: titles matching this are skipped (trailers, extras)",
    )
    p_yt.add_argument(
        "--youtube-video",
        action="store_true",
        help="Download video (for video_clip export) instead of audio-only",
    )
    p_yt.add_argument(
        "--youtube-resolution",
        default="720",
        help="Target video resolution height (default: 720)",
    )
    p_yt.add_argument(
        "--export-mode",
        choices=["storypipe", "video_clip"],
        default=None,
        help="Optionally export clips after analysis (storypipe | video_clip)",
    )
    p_yt.add_argument(
        "--render",
        action="store_true",
        help="Render 9:16 MP4 when --export-mode video_clip",
    )
    p_yt.add_argument(
        "--cleanup-after",
        action="store_true",
        help="Delete the large source video file after export to save disk space",
    )
    p_yt.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop batch on first error (default: continue processing other videos)",
    )
    # Fast mode / high-throughput batch options
    p_yt.add_argument(
        "--transcript-source",
        choices=["auto", "whisper", "youtube"],
        default="auto",
        help="Transcript source: auto (try YouTube subs first), whisper (always Whisper), youtube (subtitles only)",
    )
    p_yt.add_argument(
        "--fast-youtube",
        action="store_true",
        help="Enable fast YouTube mode: use subtitles for discovery, section downloads, hardware encoding",
    )
    p_yt.add_argument(
        "--discovery-workers",
        type=int,
        default=3,
        help="Number of parallel transcript/LLM discovery workers (default: 3)",
    )
    p_yt.add_argument(
        "--download-workers",
        type=int,
        default=2,
        help="Number of parallel download workers (default: 2, conservative for rate limits)",
    )
    p_yt.add_argument(
        "--render-workers",
        type=int,
        default=0,
        help="Number of parallel render workers (0 = auto-detect based on hardware)",
    )
    p_yt.add_argument(
        "--llm-concurrency",
        type=int,
        default=1,
        help="Number of parallel LLM chunk requests in api mode (default: 1)",
    )
    p_yt.add_argument(
        "--video-encoder",
        choices=["auto", "videotoolbox", "libx264"],
        default="auto",
        help="Video encoder: auto (detect hardware), videotoolbox (Apple Silicon), libx264 (CPU)",
    )
    p_yt.add_argument(
        "--crop-mode",
        choices=["active_speaker", "center", "left", "right", "custom"],
        default="active_speaker",
        help="Crop/framing mode (default: active_speaker for face tracking)",
    )
    p_yt.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Sample every Nth frame for face detection (1=all, 5-10 for speed)",
    )
    _add_llm_mode_args(p_yt)
    p_yt.set_defaults(func=_cmd_youtube_batch)

    # enrich-scenes
    p_es = sub.add_parser("enrich-scenes", help="Extract GM scene context into clip_manifest.json from a full transcript")
    p_es.add_argument("--manifest", required=True, help="Path to clip_manifest.json")
    p_es.add_argument("--transcript", required=True, help="Path to full_transcript.json")
    p_es.add_argument("--out", default=None, help="Output manifest path (defaults to overwriting --manifest)")
    p_es.add_argument("--clip-ids", default=None, help="Comma-separated clip_ids to enrich")
    p_es.add_argument("--top-n", type=int, default=3, help="Enrich Top-N highest-scoring clips if --clip-ids omitted")
    p_es.add_argument("--model", default=None, help="Override LLM model")
    p_es.add_argument("--overwrite", action="store_true", help="Re-extract scene_context even if already present")
    p_es.add_argument("--series-repo", default=None, help="Path to StoryPipe series repo (or world_bible/) for cast/species/rigs/assets")
    _add_llm_mode_args(p_es)
    p_es.set_defaults(func=_cmd_enrich_scenes)

    # export
    p_ex = sub.add_parser("export", help="Export clips from clip_manifest.json via a pluggable exporter")
    p_ex.add_argument("--manifest", required=True, help="Path to clip_manifest.json")
    p_ex.add_argument("--media", default=None, help="Path to local audio/video file for WAV slicing")
    p_ex.add_argument("--mode", required=True, choices=["storypipe", "video_clip"], help="Exporter mode")
    p_ex.add_argument(
        "--storypipe-mode",
        choices=["cartoon", "splitscreen"],
        default=None,
        help="StoryPipe 0.9.0 production mode when --mode storypipe (cartoon | splitscreen)",
    )
    p_ex.add_argument("--out", required=True, help="Output directory")
    p_ex.add_argument("--clip-ids", default=None, help="Comma-separated clip_ids to export")
    p_ex.add_argument("--only-approved", action="store_true", help="Only export clips with status='approved'")
    p_ex.add_argument("--max-clips", type=int, default=0, help="Export at most Top-N highest-scoring clips (0 = all)")
    p_ex.add_argument("--render", action="store_true", help="Render 9:16 MP4 with burned-in captions (video_clip mode)")
    p_ex.add_argument(
        "--no-active-speaker",
        action="store_true",
        help="Disable active-speaker 9:16 cropping and use static center crop",
    )
    p_ex.add_argument("--series-repo", default=None, help="Path to StoryPipe series repo (or world_bible/) for cast/species/rigs/assets")
    p_ex.add_argument("--webhook-url", default=None, help="Optional n8n/Metricool webhook URL")
    # Fast mode / hardware encoding options
    p_ex.add_argument(
        "--video-encoder",
        choices=["auto", "videotoolbox", "libx264"],
        default="auto",
        help="Video encoder: auto (detect hardware), videotoolbox (Apple Silicon), libx264 (CPU)",
    )
    p_ex.add_argument(
        "--render-workers",
        type=int,
        default=0,
        help="Number of parallel render workers (0 = auto-detect)",
    )
    p_ex.add_argument(
        "--crop-mode",
        choices=["active_speaker", "center", "left", "right", "custom"],
        default=None,
        help="Override crop/framing mode",
    )
    p_ex.add_argument(
        "--frame-stride",
        type=int,
        default=None,
        help="Sample every Nth frame for face detection",
    )
    p_ex.set_defaults(func=_cmd_export)

    # voice
    p_vo = sub.add_parser("voice", help="Manage Stage 1 Voice-DB real-speaker embeddings & campaign bindings")
    p_vo.add_argument("--db-dir", default=None, help="Voice-DB directory (default: voices/)")
    v_sub = p_vo.add_subparsers(dest="voice_cmd", required=True)

    p_ve = v_sub.add_parser("enroll", help="Enroll a real speaker embedding from a clean WAV sample")
    p_ve.add_argument(
        "--speaker-name",
        "--name",
        dest="speaker_name",
        required=True,
        help="Real human speaker's name (e.g. 'Max')",
    )
    p_ve.add_argument("--speaker-id", default=None, help="Optional stable real speaker_id (default: slug of name)")
    p_ve.add_argument("--campaign", default=None, help="Optional campaign ID for character binding (e.g. 'vmd-k1')")
    p_ve.add_argument(
        "--character",
        "--role",
        dest="character",
        default=None,
        help="Character name spoken in --campaign (or default if no --campaign)",
    )
    p_ve.add_argument("--default-character", default=None, help="Optional fallback character across campaigns")
    p_ve.add_argument("--audio", required=True, help="Path to WAV sample")
    p_ve.add_argument("--start", type=float, default=None, help="Optional start seconds in WAV")
    p_ve.add_argument("--end", type=float, default=None, help="Optional end seconds in WAV")
    p_ve.set_defaults(func=_cmd_voice)

    p_vb = v_sub.add_parser("bind", help="Bind an existing real speaker to a character for a campaign (or default)")
    p_vb.add_argument("--speaker-id", required=True, help="Real speaker_id in Voice-DB")
    p_vb.add_argument("--character", required=True, help="Character name (e.g. 'Borum')")
    p_vb.add_argument("--campaign", default=None, help="Campaign ID (omit to set default_character)")
    p_vb.set_defaults(func=_cmd_voice)

    p_vl = v_sub.add_parser("list", help="List enrolled real speakers and their campaign character bindings")
    p_vl.set_defaults(func=_cmd_voice)

    # sheet
    p_sh = sub.add_parser("sheet", help="Sync clip_manifest.json with Google Sheets or local review CSV")
    s_sub = p_sh.add_subparsers(dest="sheet_cmd", required=True)

    p_ss = s_sub.add_parser("sync", help="Push/pull with Google Sheets (requires GOOGLE_SHEET_ID)")
    p_ss.add_argument("--manifest", required=True, help="Path to clip_manifest.json")
    p_ss.add_argument("--direction", choices=["push", "pull", "both"], default="both")
    p_ss.set_defaults(func=_cmd_sheet)

    p_sc1 = s_sub.add_parser("export-csv", help="Export candidates to a local review CSV (no Google Sheet needed)")
    p_sc1.add_argument("--manifest", required=True, help="Path to clip_manifest.json")
    p_sc1.add_argument("--csv", required=True, help="Output CSV path")
    p_sc1.set_defaults(func=_cmd_sheet)

    p_sc2 = s_sub.add_parser("import-csv", help="Apply Go/approved/rejected & character_overrides from a local CSV")
    p_sc2.add_argument("--manifest", required=True, help="Path to clip_manifest.json")
    p_sc2.add_argument("--csv", required=True, help="Input review CSV path")
    p_sc2.set_defaults(func=_cmd_sheet)

    # agent-status
    p_as = sub.add_parser(
        "agent-status",
        help="Inspect pending/completed/invalid tasks in an --llm-mode agent directory",
    )
    p_as.add_argument("agent_dir_pos", nargs="?", default=None, help="Path to agent_tasks directory")
    p_as.add_argument("--agent-dir", default=None, help="Path to agent_tasks directory (alternative to positional)")
    p_as.set_defaults(func=_cmd_agent_status)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except AgentTasksPendingError as exc:
        print(
            f"[agent-mode] Stage '{exc.stage}': {len(exc.pending_tasks)} prompt task(s) pending "
            f"({exc.completed_count} already completed).",
            file=sys.stderr,
        )
        print(f"[agent-mode] Agent directory : {exc.agent_dir}", file=sys.stderr)
        print(f"[agent-mode] Instructions    : {exc.agent_dir / 'AGENT_INSTRUCTIONS.md'}", file=sys.stderr)
        for item in exc.pending_tasks[:10]:
            print(
                f"  - {item['task_id']}: prompts/{item['task_id']}.json -> responses/{item['task_id']}.json",
                file=sys.stderr,
            )
        if len(exc.pending_tasks) > 10:
            print(f"  ... and {len(exc.pending_tasks) - 10} more.", file=sys.stderr)
        print(
            "[agent-mode] Write the JSON responses into responses/ and re-run the exact same command.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
