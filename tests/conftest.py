"""Shared test fixtures (synthetic WAV generators)."""
from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import pytest


def make_synthetic_wav(path: Path, duration_s: float = 20.0, sr: int = 16000, freq_hz: float = 440.0, amp: float = 0.25) -> Path:
    """Write a deterministic PCM16 mono WAV file."""
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float32) / sr
    signal = amp * np.sin(2.0 * math.pi * freq_hz * t)
    pcm = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


@pytest.fixture
def synthetic_wav(tmp_path: Path) -> Path:
    return make_synthetic_wav(tmp_path / "episode_test.wav", duration_s=20.0, sr=16000)
