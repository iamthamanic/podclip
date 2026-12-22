"""Optional local audio energy & laughter-peak pre-filter.

Flags high-energy candidate windows (sudden volume spikes, rapid burst patterns typical of group laughter)
using lightweight numpy + stdlib wave on the canonical 16 kHz mono WAV.
"""
from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class EnergyWindow:
    start: float
    end: float
    rms_db: float
    peak_ratio: float
    burst_count: int
    score: float


def _read_pcm16_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sr


def detect_energy_windows(
    wav_path: str | Path,
    *,
    window_seconds: float = 20.0,
    step_seconds: float = 5.0,
    min_score: float = 0.55,
) -> list[EnergyWindow]:
    """Scan a mono PCM16 WAV for high-energy / laughter-burst candidate windows."""
    samples, sr = _read_pcm16_mono(Path(wav_path))
    if len(samples) == 0 or sr <= 0:
        return []

    duration = len(samples) / sr
    global_rms = float(np.sqrt(np.mean(samples**2)) + 1e-7)
    win_n = max(1, int(window_seconds * sr))
    step_n = max(1, int(step_seconds * sr))
    frame_n = max(1, int(0.15 * sr))  # 150ms sub-frames for laughter bursts

    raw_windows: list[EnergyWindow] = []
    pos = 0
    while pos < len(samples):
        seg = samples[pos : pos + win_n]
        if len(seg) < max(sr // 2, 1):
            break
        rms = float(np.sqrt(np.mean(seg**2)) + 1e-7)
        peak = float(np.max(np.abs(seg)))
        rms_db = 20.0 * math.log10(max(rms, 1e-7))
        rel_energy = rms / global_rms
        peak_ratio = peak / max(rms, 1e-5)

        # Count 150ms sub-frames exceeding 1.6x global RMS (proxy for laughter/excitement bursts)
        n_frames = len(seg) // frame_n
        burst_count = 0
        if n_frames > 0:
            frames = seg[: n_frames * frame_n].reshape(n_frames, frame_n)
            frame_rms = np.sqrt(np.mean(frames**2, axis=1))
            burst_count = int(np.sum(frame_rms > (1.6 * global_rms)))

        # Normalized heuristic score in [0, 1]
        energy_term = min(1.0, max(0.0, (rel_energy - 0.8) / 1.5))
        burst_term = min(1.0, burst_count / max(1.0, (window_seconds / 2.0)))
        crest_term = min(1.0, max(0.0, (peak_ratio - 2.0) / 8.0))
        score = round(0.50 * energy_term + 0.35 * burst_term + 0.15 * crest_term, 3)

        if score >= min_score:
            start_s = round(pos / sr, 2)
            end_s = round(min(duration, (pos + len(seg)) / sr), 2)
            raw_windows.append(
                EnergyWindow(
                    start=start_s,
                    end=end_s,
                    rms_db=round(rms_db, 2),
                    peak_ratio=round(peak_ratio, 2),
                    burst_count=burst_count,
                    score=score,
                )
            )
        if pos + win_n >= len(samples):
            break
        pos += step_n

    # Merge overlapping windows, keeping the highest score and exact non-overlapping burst_count
    if not raw_windows:
        return []
    merged: list[EnergyWindow] = [raw_windows[0]]
    for w in raw_windows[1:]:
        prev = merged[-1]
        if w.start <= prev.end:
            new_end = max(prev.end, w.end)
            seg_merged = samples[int(prev.start * sr) : int(new_end * sr)]
            n_frames = len(seg_merged) // frame_n
            merged_bursts = 0
            if n_frames > 0:
                frames = seg_merged[: n_frames * frame_n].reshape(n_frames, frame_n)
                frame_rms = np.sqrt(np.mean(frames**2, axis=1))
                merged_bursts = int(np.sum(frame_rms > (1.6 * global_rms)))
            merged[-1] = EnergyWindow(
                start=prev.start,
                end=new_end,
                rms_db=max(prev.rms_db, w.rms_db),
                peak_ratio=max(prev.peak_ratio, w.peak_ratio),
                burst_count=merged_bursts,
                score=max(prev.score, w.score),
            )
        else:
            merged.append(w)
    return merged
