"""End-to-end analysis pipeline: ingest -> prefilter -> transcribe -> Voice-DB -> LLM -> ClipManifest.

Cleanly separates:
- Real Speaker (speaker_id, speaker_name) resolved in Stage 1 via Voice-DB
- Spoken Character (character) resolved via campaign/episode cast + Stage 2 LLM (in roleplay mode)
  or defaulted directly to speaker_name (in talk mode, skipping RPG/OOC tagging).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import PodclipConfig, PodcastMode
from .ingest import prepare_media
from .agent_handoff import AgentTasksPendingError
from .llm import LLMClient, build_fallback_scene_context
from .manifest import ClipCandidate, ClipManifest, UnknownSpeaker
from .prefilter import EnergyWindow, detect_energy_windows
from .series_repo import apply_series_repo
from .transcribe import TranscriptSegment, TranscriptionBackend, get_transcription_backend
from .voices import VoiceDB, compute_embedding, extract_unknown_speaker_sample


@dataclass
class AnalysisResult:
    """Container for analyze_episode results including transcript segments for saving."""
    manifest: ClipManifest
    segments: list[TranscriptSegment]


def analyze_episode(
    target: str,
    config: PodclipConfig,
    *,
    episode_id: str | None = None,
    title: str | None = None,
    campaign_id: str | None = None,
    cast_overrides: dict[str, str] | None = None,
    podcast_mode: PodcastMode | None = None,
    backend: TranscriptionBackend | None = None,
    llm_client: LLMClient | None = None,
    from_rss: bool = False,
    feed_url: str | None = None,
    guid: str | None = None,
    published_at: str | None = None,
    unknown_samples_dir: str | Path | None = None,
    series_repo: str | Path | None = None,
    agent_dir: str | Path | None = None,
    youtube_video: bool = False,
    youtube_resolution: str = "720",
    keep_media: bool = False,
    keep_media_dir: str | Path | None = None,
    return_segments: bool = False,
) -> ClipManifest | AnalysisResult:
    """Run the full analysis pipeline on a single podcast/video source and return a ClipManifest."""
    apply_series_repo(config, series_repo)
    if agent_dir is not None:
        config.llm.agent_dir = str(agent_dir)
    tr_backend = backend or get_transcription_backend(
        backend=config.transcribe.backend,
        model=config.transcribe.model,
    )
    llm = llm_client or LLMClient(config.llm)
    voice_db = VoiceDB(config.voices.db_dir)
    has_enrolled_voices = len(voice_db.list_profiles()) > 0

    eff_cid, resolved_mode, campaign_cast, known_roles = config.resolve_campaign(
        campaign_id=campaign_id,
        cast_overrides=cast_overrides,
    )
    eff_mode: PodcastMode = podcast_mode or resolved_mode

    with prepare_media(
        target,
        episode_id=episode_id,
        title=title,
        language=config.language,
        cache_dir=config.cache_dir or None,
        sample_rate=16000,
        from_rss=from_rss,
        feed_url=feed_url,
        guid=guid,
        published_at=published_at,
        youtube_video=youtube_video,
        youtube_resolution=youtube_resolution,
        keep_media=keep_media,
        keep_media_dir=keep_media_dir,
    ) as media:
        media.source.campaign_id = eff_cid

        energy_windows: list[EnergyWindow] = []
        if config.prefilter.enabled:
            energy_windows = detect_energy_windows(
                media.wav_path,
                window_seconds=config.prefilter.window_seconds,
                step_seconds=config.prefilter.step_seconds,
                min_score=config.prefilter.min_score,
            )

        segments = tr_backend.transcribe(media.wav_path, language=config.transcribe.language)

        # Stage 1: Resolve real speakers (Voice-DB) + active campaign/episode character hints
        speaker_info: dict[str, dict[str, str]] = {}
        cast_map: dict[str, dict[str, str]] = {}
        unknown_speakers: list[UnknownSpeaker] = []

        seen_speakers: dict[str, tuple[float, float]] = {}
        for seg in segments:
            if seg.speaker_id not in seen_speakers:
                seen_speakers[seg.speaker_id] = (seg.start, seg.end)

        for raw_spk_id, (s_start, s_end) in seen_speakers.items():
            matched = None
            if has_enrolled_voices:
                emb = compute_embedding(media.wav_path, start=s_start, end=s_end)
                matched, _score = voice_db.match(emb, threshold=config.voices.similarity_threshold)

            if matched is not None:
                canon_id = matched.speaker_id
                real_name = matched.speaker_name
                resolved_char = matched.resolve_character(
                    campaign_id=eff_cid,
                    campaign_cast=campaign_cast,
                    cast_overrides=cast_overrides,
                    podcast_mode=eff_mode,
                )
            else:
                canon_id = raw_spk_id
                real_name = raw_spk_id
                if eff_mode == "talk":
                    resolved_char = real_name
                else:
                    resolved_char = (
                        (cast_overrides or {}).get(raw_spk_id)
                        or campaign_cast.get(raw_spk_id)
                        or real_name
                    )
                if has_enrolled_voices:
                    if unknown_samples_dir is not None:
                        unk = extract_unknown_speaker_sample(
                            media.wav_path,
                            temp_speaker_id=raw_spk_id,
                            start=s_start,
                            end=s_end,
                            out_dir=unknown_samples_dir,
                            max_seconds=config.voices.unknown_sample_seconds,
                        )
                    else:
                        unk = UnknownSpeaker(
                            temp_speaker_id=raw_spk_id,
                            sample_start=s_start,
                            sample_end=min(s_end, s_start + config.voices.unknown_sample_seconds),
                        )
                    unknown_speakers.append(unk)

            speaker_info[raw_spk_id] = {
                "speaker_id": canon_id,
                "speaker_name": real_name,
                "character": resolved_char,
            }
            cast_map[canon_id] = {
                "speaker_name": real_name,
                "character": resolved_char,
            }

        # Stage 2: Character/role tagging (only in roleplay mode; talk mode keeps real speaker_name)
        if eff_mode == "talk":
            roles = {
                s.segment_id: speaker_info[s.speaker_id]["speaker_name"]
                for s in segments
            }
        else:
            roles = llm.tag_roles(
                segments,
                known_roles=known_roles,
                speaker_hints=speaker_info,
                campaign_id=eff_cid,
                character_profiles=config.storypipe.character_notes or None,
            )

        clips = llm.score_clips(
            segments,
            roles,
            episode_title=media.source.title,
            energy_windows=energy_windows,
            speaker_info=speaker_info,
            podcast_mode=eff_mode,
        )

        scene_enriched = 0
        if (
            eff_mode == "roleplay"
            and config.storypipe.scene_context_enabled
            and config.storypipe.scene_context_top_n > 0
            and clips
        ):
            scene_enriched = enrich_clips_scene_context(
                clips,
                segments,
                config,
                llm_client=llm,
                roles=roles,
                speaker_info=speaker_info,
                episode_title=media.source.title,
            )

        manifest = ClipManifest(
            source=media.source,
            clips=clips,
            unknown_speakers=unknown_speakers,
            campaign_id=eff_cid,
            cast_map=cast_map,
            metadata={
                "podcast_name": config.podcast_name,
                "podcast_mode": eff_mode,
                "llm_model": config.llm.model,
                "transcribe_backend": tr_backend.name,
                "energy_windows_detected": len(energy_windows),
                "scene_context_enriched": scene_enriched,
            },
        )
        if return_segments:
            return AnalysisResult(manifest=manifest, segments=segments)
        return manifest


def enrich_clips_scene_context(
    clips: list[ClipCandidate],
    full_segments: list[TranscriptSegment],
    config: PodclipConfig,
    *,
    llm_client: LLMClient | None = None,
    roles: dict[str, str] | None = None,
    speaker_info: dict[str, dict[str, str]] | None = None,
    episode_title: str = "",
    top_n: int | None = None,
    clip_ids: list[str] | None = None,
    overwrite: bool = False,
    series_repo: str | Path | None = None,
) -> int:
    """Enrich selected (or Top-N) clips with GM scene context from the surrounding episode transcript.

    Falls back gracefully to a deterministic minimal SceneContext if the LLM is unavailable or fails.
    Returns the number of clips enriched.
    """
    apply_series_repo(config, series_repo)
    sp_cfg = config.storypipe
    if clip_ids:
        wanted = set(clip_ids)
        targets = [c for c in clips if c.clip_id in wanted]
    else:
        limit = sp_cfg.scene_context_top_n if top_n is None else int(top_n)
        if limit <= 0:
            return 0
        targets = sorted(clips, key=lambda c: c.score, reverse=True)[:limit]

    llm = llm_client or LLMClient(config.llm)
    pending_targets = [c for c in targets if c.scene_context is None or overwrite]
    if not pending_targets:
        return 0

    if llm._is_agent_mode():
        batch_results = llm.extract_scene_contexts_batch(
            pending_targets,
            full_segments,
            roles=roles,
            speaker_info=speaker_info,
            known_backgrounds=sp_cfg.known_backgrounds or None,
            known_props=sp_cfg.known_props or None,
            allowed_performances=sp_cfg.allowed_performances or None,
            character_profiles=sp_cfg.character_notes or None,
            lookback_seconds=sp_cfg.scene_context_lookback_seconds,
            lookahead_seconds=sp_cfg.scene_context_lookahead_seconds,
            episode_title=episode_title,
            default_background=sp_cfg.default_background,
        )
        for clip in pending_targets:
            clip.scene_context = batch_results[clip.clip_id]
        return len(pending_targets)

    enriched = 0
    for clip in pending_targets:
        try:
            clip.scene_context = llm.extract_scene_context(
                clip,
                full_segments,
                roles=roles,
                speaker_info=speaker_info,
                known_backgrounds=sp_cfg.known_backgrounds or None,
                known_props=sp_cfg.known_props or None,
                allowed_performances=sp_cfg.allowed_performances or None,
                character_profiles=sp_cfg.character_notes or None,
                lookback_seconds=sp_cfg.scene_context_lookback_seconds,
                lookahead_seconds=sp_cfg.scene_context_lookahead_seconds,
                episode_title=episode_title,
                default_background=sp_cfg.default_background,
            )
        except AgentTasksPendingError:
            raise
        except Exception:
            clip.scene_context = build_fallback_scene_context(
                clip,
                default_background=sp_cfg.default_background,
            )
        enriched += 1
    return enriched
