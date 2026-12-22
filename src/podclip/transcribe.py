"""Pluggable transcription backends producing word-level timings.

Backends:
- mlx: mlx-whisper for fast Apple Silicon Mac backfill
- faster-whisper: CPU/GPU backend for Linux & GitHub Actions
- mock: deterministic synthetic transcript for tests & offline dry-runs
"""
from __future__ import annotations

import platform
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .manifest import WordTiming


def _load_pcm16_16k_mono(wav_path: Path) -> np.ndarray | None:
    """Fast-path loader for canonical 16 kHz mono PCM16 WAV -> float32 ndarray in [-1, 1].

    Bypasses PyAV decoding in faster-whisper (which breaks on PyAV >= 19 due to removed
    metadata_errors kwarg) when the input is already a canonical 16 kHz PCM16 WAV.
    """
    try:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getframerate() != 16000 or wf.getsampwidth() != 2:
                return None
            n_channels = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
    except (wave.Error, OSError):
        return None
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1).astype(np.float32)
    return audio


@dataclass
class TranscriptSegment:
    segment_id: str
    start: float
    end: float
    text: str
    speaker_id: str = "SPEAKER_00"
    words: list[WordTiming] = field(default_factory=list)


class TranscriptionBackend(ABC):
    name: str

    @abstractmethod
    def transcribe(self, wav_path: Path, language: str = "de") -> list[TranscriptSegment]:
        """Transcribe canonical mono WAV into segments with word-level timings."""


class MockTranscriptionBackend(TranscriptionBackend):
    """Deterministic backend for tests and offline verification."""

    name = "mock"

    def transcribe(self, wav_path: Path, language: str = "de") -> list[TranscriptSegment]:
        script = [
            ("SPEAKER_00", 0.0, 2.8, "Willkommen zurück bei Verprügelt mit Drachen!"),
            ("SPEAKER_01", 3.0, 5.6, "Moment, ich würfle erst mal auf Überreden, plus drei."),
            ("SPEAKER_01", 5.8, 8.9, "Faruk tritt die Tavernen-Tür ein und ruft: Wo ist der Drache?"),
            ("SPEAKER_02", 9.1, 12.2, "Gumo klaut währenddessen heimlich zwölf Goldmünzen vom Tresen!"),
            ("SPEAKER_00", 12.4, 15.0, "Der Wirt schaut dich an und sagt: Das ist meine Kasse!"),
            ("SPEAKER_02", 15.2, 17.8, "Gumo grinst nur: Ich bin der Finanzprüfer, vertrau mir!"),
        ]
        segments: list[TranscriptSegment] = []
        for idx, (spk, start, end, text) in enumerate(script, start=1):
            raw_words = text.split()
            step = (end - start) / max(1, len(raw_words))
            words = [
                WordTiming(
                    word=w,
                    start=round(start + i * step, 3),
                    end=round(start + (i + 1) * step, 3),
                )
                for i, w in enumerate(raw_words)
            ]
            segments.append(
                TranscriptSegment(
                    segment_id=f"seg_{idx:04d}",
                    start=start,
                    end=end,
                    text=text,
                    speaker_id=spk,
                    words=words,
                )
            )
        return segments


class FasterWhisperBackend(TranscriptionBackend):
    """CPU/GPU transcription via faster-whisper with word timestamps."""

    name = "faster-whisper"

    def __init__(self, model_name: str = "large-v3-turbo", compute_type: str = "int8") -> None:
        self.model_name = model_name
        self.compute_type = compute_type

    def transcribe(self, wav_path: Path, language: str = "de") -> list[TranscriptSegment]:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run: pip install 'podclip[whisper]'"
            ) from exc

        model = WhisperModel(self.model_name, device="auto", compute_type=self.compute_type)
        audio_input = _load_pcm16_16k_mono(Path(wav_path))
        raw_segments, _info = model.transcribe(
            audio_input if audio_input is not None else str(wav_path),
            language=language,
            word_timestamps=True,
            vad_filter=True,
        )
        segments: list[TranscriptSegment] = []
        for idx, seg in enumerate(raw_segments, start=1):
            words = [
                WordTiming(
                    word=(w.word or "").strip(),
                    start=round(float(w.start), 3),
                    end=round(float(w.end), 3),
                )
                for w in (seg.words or [])
                if (w.word or "").strip()
            ]
            segments.append(
                TranscriptSegment(
                    segment_id=f"seg_{idx:04d}",
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=(seg.text or "").strip(),
                    speaker_id="SPEAKER_00",
                    words=words,
                )
            )
        return segments


class MlxWhisperBackend(TranscriptionBackend):
    """Apple Silicon transcription via mlx-whisper with word timestamps."""

    name = "mlx"

    def __init__(self, model_name: str = "mlx-community/whisper-large-v3-turbo") -> None:
        self.model_name = model_name

    def transcribe(self, wav_path: Path, language: str = "de") -> list[TranscriptSegment]:
        try:
            import mlx_whisper
        except ImportError as exc:
            raise RuntimeError(
                "mlx-whisper is not installed. Run: pip install 'podclip[mlx]'"
            ) from exc

        result = mlx_whisper.transcribe(
            str(wav_path),
            path_or_hf_repo=self.model_name,
            language=language,
            word_timestamps=True,
        )
        segments: list[TranscriptSegment] = []
        for idx, seg in enumerate(result.get("segments", []), start=1):
            words = [
                WordTiming(
                    word=(w.get("word") or "").strip(),
                    start=round(float(w.get("start", seg["start"])), 3),
                    end=round(float(w.get("end", seg["end"])), 3),
                )
                for w in seg.get("words", [])
                if (w.get("word") or "").strip()
            ]
            segments.append(
                TranscriptSegment(
                    segment_id=f"seg_{idx:04d}",
                    start=round(float(seg["start"]), 3),
                    end=round(float(seg["end"]), 3),
                    text=(seg.get("text") or "").strip(),
                    speaker_id="SPEAKER_00",
                    words=words,
                )
            )
        return segments


def get_transcription_backend(backend: str = "auto", model: str = "large-v3-turbo") -> TranscriptionBackend:
    """Resolve transcription backend name to an instance."""
    name = backend.lower().strip()
    if name == "mock":
        return MockTranscriptionBackend()
    if name == "mlx":
        return MlxWhisperBackend(model_name=model if "/" in model else f"mlx-community/whisper-{model}")
    if name in {"faster-whisper", "whisper", "whisperx"}:
        return FasterWhisperBackend(model_name=model)
    if name == "auto":
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            try:
                import mlx_whisper  # noqa: F401
                return MlxWhisperBackend(model_name=model if "/" in model else f"mlx-community/whisper-{model}")
            except ImportError:
                pass
        try:
            import faster_whisper  # noqa: F401
            return FasterWhisperBackend(model_name=model)
        except ImportError:
            raise RuntimeError(
                "No transcription backend installed. Install 'podclip[mlx]' (Apple Silicon) "
                "or 'podclip[whisper]' (CPU/Linux), or pass --backend mock for testing."
            )
    raise ValueError(f"Unknown transcription backend: {backend}")
