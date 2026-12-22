"""Regression tests for real-world E2E issues discovered on live podcast audio."""
from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest

from podclip.config import LLMConfig, PodclipConfig, load_config
from podclip.exporters.storypipe import StoryPipeExporter
from podclip.llm import LLMClient
from podclip.manifest import ClipCandidate, ClipLine, ClipManifest, MediaSource, WordTiming
from podclip.prefilter import detect_energy_windows
from podclip.transcribe import _load_pcm16_16k_mono


def _write_sine_wav(path: Path, duration_s: float = 2.0, sr: int = 16000, amp: float = 0.4) -> Path:
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float32) / sr
    samples = (amp * np.sin(2.0 * math.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def test_load_pcm16_16k_mono_bypasses_pyav(tmp_path: Path) -> None:
    wav_16k = _write_sine_wav(tmp_path / "canon.wav", duration_s=1.0, sr=16000)
    arr = _load_pcm16_16k_mono(wav_16k)
    assert arr is not None
    assert arr.dtype == np.float32
    assert arr.shape == (16000,)
    assert float(np.max(np.abs(arr))) <= 1.0

    # Non-16kHz WAV falls back to None (path-based decoding)
    wav_8k = _write_sine_wav(tmp_path / "low.wav", duration_s=0.5, sr=8000)
    assert _load_pcm16_16k_mono(wav_8k) is None


def test_prefilter_merged_burst_count_does_not_overcount(tmp_path: Path) -> None:
    sr = 16000
    # 120s audio: quiet background + a loud 30s burst block in the middle
    n_total = 120 * sr
    data = np.full(n_total, 0.02, dtype=np.float32)
    t = np.arange(30 * sr, dtype=np.float32) / sr
    data[40 * sr : 70 * sr] = 0.85 * np.sin(2.0 * math.pi * 300.0 * t)
    wav_path = tmp_path / "burst.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((data * 32767.0).astype(np.int16).tobytes())

    windows = detect_energy_windows(wav_path, window_seconds=20.0, step_seconds=5.0, min_score=0.55)
    assert len(windows) >= 1
    for w in windows:
        max_possible_frames = int((w.end - w.start) / 0.15) + 1
        assert w.burst_count <= max_possible_frames


def test_llm_reasoning_effort_config_and_400_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_REASONING_EFFORT", "none")
    cfg = load_config()
    assert cfg.llm.reasoning_effort is None

    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    cfg2 = load_config()
    assert cfg2.llm.reasoning_effort == "low"

    seen_payloads: list[dict] = []

    class FakeResp:
        def __init__(self, status_code: int, body: dict) -> None:
            self.status_code = status_code
            self._body = body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=httpx.Request("POST", "http://x"), response=httpx.Response(self.status_code))

        def json(self) -> dict:
            return self._body

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def post(self, url, headers=None, json=None):
            seen_payloads.append(dict(json))
            if "reasoning_effort" in json:
                return FakeResp(400, {"error": "unknown field reasoning_effort"})
            return FakeResp(200, {"choices": [{"message": {"content": "{\"ok\": true}"}}]})

    monkeypatch.setattr(httpx, "Client", FakeClient)
    client = LLMClient(LLMConfig(base_url="https://example.com/v1", api_key="k", model="m", reasoning_effort="low"))
    out = client.complete("sys", "usr")
    assert json.loads(out) == {"ok": True}
    assert len(seen_payloads) == 2
    assert seen_payloads[0].get("reasoning_effort") == "low"
    assert "reasoning_effort" not in seen_payloads[1]


def test_storypipe_batch_export_skips_all_ooc_clip(tmp_path: Path) -> None:
    wav = _write_sine_wav(tmp_path / "ep.wav", duration_s=4.0, sr=16000)
    ooc_clip = ClipCandidate(
        clip_id="clip_ooc",
        title="Only OOC",
        score=8.0,
        reason="test",
        status="approved",
        lines=[
            ClipLine(
                line_id="ooc_L01", start=0.2, end=1.0, speaker_id="jonas", speaker_name="Jonas",
                role="OOC", character=None, text="Ich würfle mal.", words=[WordTiming("Ich", 0.2, 0.5)],
            )
        ],
    )
    good_clip = ClipCandidate(
        clip_id="clip_good",
        title="In-Character Clip",
        score=9.0,
        reason="test",
        status="approved",
        lines=[
            ClipLine(
                line_id="good_L01", start=1.2, end=2.5, speaker_id="jonas", speaker_name="Jonas",
                role="Faruk", character="Faruk", text="Auf in die Taverne!", words=[WordTiming("Auf", 1.2, 1.5)],
            )
        ],
    )
    manifest = ClipManifest(
        source=MediaSource(kind="audio", episode_id="ep_test", title="Test", media_path=str(wav), duration=4.0, language="de"),
        clips=[ooc_clip, good_clip],
    )
    res = StoryPipeExporter().export(manifest, wav, tmp_path / "out", config=PodclipConfig(), only_approved=True)
    assert len(res.exported_clips) == 1
    assert res.exported_clips[0]["clip_id"] == "clip_good"
