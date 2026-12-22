"""End-to-end analysis pipeline: ingest -> prefilter -> transcribe -> Voice-DB -> LLM -> ClipManifest.

Cleanly separates:
- Real Speaker (speaker_id, speaker_name) resolved in Stage 1 via Voice-DB
- Spoken Character (character) resolved via campaign/episode cast + Stage 2 LLM (in roleplay mode)
  or defaulted directly to speaker_name (in talk mode, skipping RPG/OOC tagging).
"""
from __future__ import annotations

from pathlib import Path

from .config import PodclipConfig, PodcastMode
from .ingest import prepare_media
from .llm import LLMClient
from .manifest import ClipManifest, UnknownSpeaker
from .prefilter import EnergyWindow, detect_energy_windows
from .transcribe import TranscriptionBackend, get_transcription_backend
from .voices import VoiceDB, compute_embedding, extract_unknown_speaker_sample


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
) -> ClipManifest:
    """Run the full analysis pipeline on a single podcast/video source and return a ClipManifest."""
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
            )

        clips = llm.score_clips(
            segments,
            roles,
            episode_title=media.source.title,
            energy_windows=energy_windows,
            speaker_info=speaker_info,
            podcast_mode=eff_mode,
        )

        return ClipManifest(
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
            },
        )
