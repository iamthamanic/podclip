"""Stage 1 Speaker Recognition: lightweight Voice-DB (~2 KB JSON embeddings/speaker, NO audio in repo).

Supports enrolling fixed speakers (e.g. Faruk-Spieler, Gumo-Spieler, Spielleiter), cosine-similarity matching,
and extracting short 5-10s samples for unknown guest speakers to name once in the review sheet.
"""
from __future__ import annotations

import json
import subprocess
import wave
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .ingest import slugify_id
from .manifest import UnknownSpeaker

EMBEDDING_DIM = 64


@dataclass
class VoiceProfile:
    speaker_id: str
    display_name: str
    default_role: str
    embedding: list[float]
    extractor: str = "spectral-mfcc-64"
    created_utc: str = ""


def _read_wav_segment(wav_path: Path, start: float | None = None, end: float | None = None) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        n_frames = wf.getnframes()
        start_f = max(0, int((start or 0.0) * sr))
        end_f = n_frames if end is None else min(n_frames, int(end * sr))
        wf.setpos(min(start_f, n_frames))
        raw = wf.readframes(max(0, end_f - start_f))
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1 and len(data) > 0:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sr


def compute_embedding(
    wav_path: str | Path,
    *,
    start: float | None = None,
    end: float | None = None,
    dim: int = EMBEDDING_DIM,
) -> np.ndarray:
    """Compute a compact L2-normalized 64-D spectral voice embedding (zero heavy GPU deps).

    Uses log-magnitude FFT filterbank mean + std across short frames, producing a ~1-2 KB JSON vector.
    """
    samples, sr = _read_wav_segment(Path(wav_path), start=start, end=end)
    if len(samples) < 512:
        vec = np.zeros(dim, dtype=np.float32)
        vec[0] = 1.0
        return vec

    frame_len = 512
    hop = 256
    n_frames = max(1, (len(samples) - frame_len) // hop + 1)
    window = np.hanning(frame_len).astype(np.float32)

    bands = dim // 2
    specs = []
    for i in range(min(n_frames, 800)):
        chunk = samples[i * hop : i * hop + frame_len]
        if len(chunk) < frame_len:
            chunk = np.pad(chunk, (0, frame_len - len(chunk)))
        mag = np.abs(np.fft.rfft(chunk * window)) + 1e-6
        log_mag = np.log(mag)
        # Pool spectrum into 'bands' log-spaced bins
        edges = np.unique(np.geomspace(1, len(log_mag), bands + 1).astype(int))
        pooled = np.zeros(bands, dtype=np.float32)
        for b in range(min(bands, len(edges) - 1)):
            pooled[b] = float(np.mean(log_mag[edges[b] : max(edges[b] + 1, edges[b + 1])]))
        specs.append(pooled)

    mat = np.stack(specs, axis=0)
    feat = np.concatenate([mat.mean(axis=0), mat.std(axis=0)]).astype(np.float32)
    norm_val = float(np.linalg.norm(feat))
    if norm_val > 1e-8:
        feat = feat / norm_val
    return feat


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class VoiceDB:
    """File-backed speaker embedding store (voices/<speaker_id>.json, ~2 KB each, no audio)."""

    def __init__(self, db_dir: str | Path = "voices") -> None:
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)

    def _profile_path(self, speaker_id: str) -> Path:
        return self.db_dir / f"{slugify_id(speaker_id)}.json"

    def list_profiles(self) -> list[VoiceProfile]:
        profiles: list[VoiceProfile] = []
        for p in sorted(self.db_dir.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            profiles.append(VoiceProfile(**data))
        return profiles

    def enroll(
        self,
        *,
        display_name: str,
        default_role: str,
        wav_path: str | Path,
        speaker_id: str | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> VoiceProfile:
        sid = slugify_id(speaker_id or display_name)
        emb = compute_embedding(wav_path, start=start, end=end)
        profile = VoiceProfile(
            speaker_id=sid,
            display_name=display_name,
            default_role=default_role,
            embedding=[round(float(x), 6) for x in emb.tolist()],
            created_utc=datetime.now(timezone.utc).isoformat(),
        )
        out = self._profile_path(sid)
        out.write_text(json.dumps(asdict(profile), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return profile

    def match(
        self,
        embedding: np.ndarray,
        threshold: float = 0.78,
    ) -> tuple[VoiceProfile | None, float]:
        best_profile: VoiceProfile | None = None
        best_score = -1.0
        for prof in self.list_profiles():
            score = cosine_similarity(embedding, np.asarray(prof.embedding, dtype=np.float32))
            if score > best_score:
                best_score = score
                best_profile = prof
        if best_profile is not None and best_score >= threshold:
            return best_profile, round(best_score, 4)
        return None, round(max(0.0, best_score), 4)


def extract_unknown_speaker_sample(
    wav_path: str | Path,
    *,
    temp_speaker_id: str,
    start: float,
    end: float,
    out_dir: str | Path,
    max_seconds: float = 8.0,
) -> UnknownSpeaker:
    """Cut a short 5-10s sample WAV for an unknown guest speaker so Ben can name them once."""
    clip_end = min(end, start + max_seconds)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sample_file = out / f"{slugify_id(temp_speaker_id)}_sample.wav"

    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, start):.3f}",
            "-to",
            f"{max(start + 0.5, clip_end):.3f}",
            "-i",
            str(wav_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(sample_file),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return UnknownSpeaker(
        temp_speaker_id=temp_speaker_id,
        sample_start=round(start, 3),
        sample_end=round(clip_end, 3),
        sample_path=str(sample_file),
        sample_url=None,
    )
