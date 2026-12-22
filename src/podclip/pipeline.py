"""End-to-end analysis pipeline: ingest -> prefilter -> transcribe -> Voice-DB -> LLM -> ClipManifest."""
from __future__ import annotations

from pathlib import Path

from .config import PodclipConfig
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
        energy_windows: list[EnergyWindow] = []
        if config.prefilter.enabled:
            energy_windows = detect_energy_windows(
                media.wav_path,
                window_seconds=config.prefilter.window_seconds,
                step_seconds=config.prefilter.step_seconds,
                min_score=config.prefilter.min_score,
            )

        segments = tr_backend.transcribe(media.wav_path, language=config.transcribe.language)

        # Stage 1: Match diarized speakers against Voice-DB embeddings
        speaker_hints: dict[str, str] = {}
        unknown_speakers: list[UnknownSpeaker] = []
        if has_enrolled_voices:
            seen_speakers: dict[str, tuple[float, float]] = {}
            for seg in segments:
                if seg.speaker_id not in seen_speakers:
                    seen_speakers[seg.speaker_id] = (seg.start, seg.end)

            for spk_id, (s_start, s_end) in seen_speakers.items():
                emb = compute_embedding(media.wav_path, start=s_start, end=s_end)
                matched, _score = voice_db.match(emb, threshold=config.voices.similarity_threshold)
                if matched is not None:
                    speaker_hints[spk_id] = f"{matched.display_name} ({matched.default_role})"
                else:
                    if unknown_samples_dir is not None:
                        unk = extract_unknown_speaker_sample(
                            media.wav_path,
                            temp_speaker_id=spk_id,
                            start=s_start,
                            end=s_end,
                            out_dir=unknown_samples_dir,
                            max_seconds=config.voices.unknown_sample_seconds,
                        )
                    else:
                        unk = UnknownSpeaker(
                            temp_speaker_id=spk_id,
                            sample_start=s_start,
                            sample_end=min(s_end, s_start + config.voices.unknown_sample_seconds),
                        )
                    unknown_speakers.append(unk)

        # Stage 2: LLM Role Tagging + Viral Clip & Cold-Open Scoring + visual_cues
        roles = llm.tag_roles(
            segments,
            known_roles=config.known_roles,
            speaker_hints=speaker_hints,
        )
        clips = llm.score_clips(
            segments,
            roles,
            episode_title=media.source.title,
            energy_windows=energy_windows,
        )

        return ClipManifest(
            source=media.source,
            clips=clips,
            unknown_speakers=unknown_speakers,
            metadata={
                "podcast_name": config.podcast_name,
                "llm_model": config.llm.model,
                "transcribe_backend": tr_backend.name,
                "energy_windows_detected": len(energy_windows),
            },
        )
