"""Stage 1 Speaker Recognition: lightweight Voice-DB (~2 KB JSON embeddings/speaker, NO audio in repo).

Explicitly decouples the REAL SPEAKER (speaker_id, speaker_name) from the SPOKEN CHARACTER:
- One real human speaker can be enrolled once and bound to different characters across campaigns
  (e.g. campaign_characters = {"vmd-k1": "Faruk", "vmd-k2": "Borum"}).
- For normal talk podcasts (or when no separate character binding exists), character defaults to speaker_name.
"""
from __future__ import annotations

import json
import subprocess
import wave
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .ingest import slugify_id
from .manifest import UnknownSpeaker

EMBEDDING_DIM = 64


@dataclass
class VoiceProfile:
    speaker_id: str
    speaker_name: str
    embedding: list[float]
    campaign_characters: dict[str, str] = field(default_factory=dict)
    default_character: str = ""
    extractor: str = "spectral-mfcc-64"
    created_utc: str = ""

    @property
    def display_name(self) -> str:
        """Backward-compatible alias for speaker_name."""
        return self.speaker_name

    @property
    def default_role(self) -> str:
        """Backward-compatible alias for default_character (falling back to speaker_name)."""
        return self.default_character or self.speaker_name

    def resolve_character(
        self,
        *,
        campaign_id: str | None = None,
        campaign_cast: dict[str, str] | None = None,
        cast_overrides: dict[str, str] | None = None,
        podcast_mode: str = "roleplay",
    ) -> str:
        """Resolve which character this real speaker is voicing in the given context.

        In 'talk' mode, always returns speaker_name.
        In 'roleplay' mode, priority is:
          1. per-episode cast_overrides (by speaker_id or speaker_name)
          2. campaign_cast from config (by speaker_id or speaker_name)
          3. Voice-DB campaign_characters[campaign_id]
          4. Voice-DB default_character
          5. fallback to speaker_name
        """
        if podcast_mode == "talk":
            return self.speaker_name

        if cast_overrides:
            if self.speaker_id in cast_overrides:
                return cast_overrides[self.speaker_id]
            if self.speaker_name in cast_overrides:
                return cast_overrides[self.speaker_name]

        if campaign_cast:
            if self.speaker_id in campaign_cast:
                return campaign_cast[self.speaker_id]
            if self.speaker_name in campaign_cast:
                return campaign_cast[self.speaker_name]

        if campaign_id and campaign_id in self.campaign_characters:
            return self.campaign_characters[campaign_id]

        if self.default_character:
            return self.default_character

        return self.speaker_name

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VoiceProfile:
        speaker_name = data.get("speaker_name") or data.get("display_name") or data["speaker_id"]
        default_char = data.get("default_character")
        if default_char is None:
            default_char = data.get("default_role") or ""
        return cls(
            speaker_id=data["speaker_id"],
            speaker_name=str(speaker_name),
            embedding=[float(x) for x in data.get("embedding", [])],
            campaign_characters={
                str(k): str(v) for k, v in (data.get("campaign_characters") or {}).items()
            },
            default_character=str(default_char),
            extractor=str(data.get("extractor", "spectral-mfcc-64")),
            created_utc=str(data.get("created_utc", "")),
        )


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
    samples, _sr = _read_wav_segment(Path(wav_path), start=start, end=end)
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
    """File-backed real-speaker embedding store (voices/<speaker_id>.json, ~2 KB each, no audio)."""

    def __init__(self, db_dir: str | Path = "voices") -> None:
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)

    def _profile_path(self, speaker_id: str) -> Path:
        return self.db_dir / f"{slugify_id(speaker_id)}.json"

    def get_profile(self, speaker_id: str) -> VoiceProfile | None:
        p = self._profile_path(speaker_id)
        if not p.is_file():
            return None
        return VoiceProfile.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def list_profiles(self) -> list[VoiceProfile]:
        profiles: list[VoiceProfile] = []
        for p in sorted(self.db_dir.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            profiles.append(VoiceProfile.from_dict(data))
        return profiles

    def enroll(
        self,
        *,
        wav_path: str | Path,
        speaker_name: str | None = None,
        display_name: str | None = None,
        speaker_id: str | None = None,
        campaign_id: str | None = None,
        character: str | None = None,
        default_character: str | None = None,
        default_role: str | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> VoiceProfile:
        real_name = (speaker_name or display_name or "").strip()
        if not real_name:
            raise ValueError("speaker_name is required to enroll a speaker")
        sid = slugify_id(speaker_id or real_name.lower())
        existing = self.get_profile(sid)

        emb = compute_embedding(wav_path, start=start, end=end)
        campaign_chars = dict(existing.campaign_characters) if existing else {}
        if campaign_id and character:
            campaign_chars[campaign_id] = character

        eff_default = existing.default_character if existing else ""
        if default_character is not None:
            eff_default = default_character
        elif default_role is not None:
            eff_default = default_role
        elif character and not campaign_id:
            eff_default = character

        profile = VoiceProfile(
            speaker_id=sid,
            speaker_name=real_name,
            embedding=[round(float(x), 6) for x in emb.tolist()],
            campaign_characters=campaign_chars,
            default_character=eff_default,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )
        out = self._profile_path(sid)
        out.write_text(json.dumps(asdict(profile), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return profile

    def bind_character(
        self,
        *,
        speaker_id: str,
        character: str,
        campaign_id: str | None = None,
    ) -> VoiceProfile:
        """Bind or update a real speaker's character for a specific campaign (or default)."""
        prof = self.get_profile(speaker_id)
        if prof is None:
            raise FileNotFoundError(f"Speaker '{speaker_id}' not found in Voice-DB ({self.db_dir})")
        if campaign_id:
            prof.campaign_characters[campaign_id] = character
        else:
            prof.default_character = character
        out = self._profile_path(prof.speaker_id)
        out.write_text(json.dumps(asdict(prof), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return prof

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
