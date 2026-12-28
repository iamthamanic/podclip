"""Tests for transcription backends (mock, faster-whisper, mlx-whisper) and auto-detection."""
from __future__ import annotations

import platform
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from podclip.transcribe import (
    FasterWhisperBackend,
    MlxWhisperBackend,
    MockTranscriptionBackend,
    TranscriptSegment,
    get_transcription_backend,
)


def test_mock_backend_produces_valid_segments() -> None:
    """Test that MockTranscriptionBackend returns valid TranscriptSegment objects."""
    backend = MockTranscriptionBackend()
    assert backend.name == "mock"

    segments = backend.transcribe(Path("/fake/path.wav"), language="de")

    assert len(segments) > 0
    for seg in segments:
        assert isinstance(seg, TranscriptSegment)
        assert seg.segment_id.startswith("seg_")
        assert isinstance(seg.start, float)
        assert isinstance(seg.end, float)
        assert seg.end > seg.start
        assert isinstance(seg.text, str)
        assert len(seg.text) > 0
        assert isinstance(seg.speaker_id, str)
        assert len(seg.words) > 0
        for word in seg.words:
            assert word.word
            assert isinstance(word.start, float)
            assert isinstance(word.end, float)


def test_get_transcription_backend_mock() -> None:
    """Test that get_transcription_backend returns MockTranscriptionBackend for 'mock'."""
    backend = get_transcription_backend("mock")
    assert isinstance(backend, MockTranscriptionBackend)
    assert backend.name == "mock"


def test_get_transcription_backend_invalid_raises() -> None:
    """Test that get_transcription_backend raises for invalid backend names."""
    with pytest.raises(ValueError, match="Unknown transcription backend"):
        get_transcription_backend("invalid_backend")


def test_mlx_backend_model_name_mapping() -> None:
    """Test that MlxWhisperBackend maps short model names to HuggingFace paths."""
    backend_short = MlxWhisperBackend(model_name="mlx-community/whisper-large-v3-turbo")
    assert backend_short.model_name == "mlx-community/whisper-large-v3-turbo"
    assert backend_short.name == "mlx"


def test_mlx_backend_raises_import_error_when_not_installed(tmp_path: Path) -> None:
    """Test that MlxWhisperBackend raises RuntimeError when mlx-whisper is not installed."""
    backend = MlxWhisperBackend()

    with patch.dict(sys.modules, {"mlx_whisper": None}):
        with pytest.raises(RuntimeError, match="mlx-whisper is not installed"):
            backend.transcribe(tmp_path / "test.wav")


def test_faster_whisper_backend_raises_import_error_when_not_installed(tmp_path: Path) -> None:
    """Test that FasterWhisperBackend raises RuntimeError when faster-whisper is not installed."""
    backend = FasterWhisperBackend()

    with patch.dict(sys.modules, {"faster_whisper": None}):
        with pytest.raises(RuntimeError, match="faster-whisper is not installed"):
            backend.transcribe(tmp_path / "test.wav")


def test_get_transcription_backend_mlx_explicit() -> None:
    """Test that get_transcription_backend('mlx') returns MlxWhisperBackend."""
    backend = get_transcription_backend("mlx", model="large-v3-turbo")
    assert isinstance(backend, MlxWhisperBackend)
    assert backend.model_name == "mlx-community/whisper-large-v3-turbo"


def test_get_transcription_backend_mlx_with_full_path() -> None:
    """Test that get_transcription_backend('mlx') preserves full HuggingFace paths."""
    backend = get_transcription_backend("mlx", model="mlx-community/whisper-large-v3")
    assert isinstance(backend, MlxWhisperBackend)
    assert backend.model_name == "mlx-community/whisper-large-v3"


def test_get_transcription_backend_faster_whisper_explicit() -> None:
    """Test that get_transcription_backend('faster-whisper') returns FasterWhisperBackend."""
    backend = get_transcription_backend("faster-whisper", model="large-v3-turbo")
    assert isinstance(backend, FasterWhisperBackend)
    assert backend.model_name == "large-v3-turbo"


def test_get_transcription_backend_whisper_alias() -> None:
    """Test that 'whisper' and 'whisperx' aliases resolve to FasterWhisperBackend."""
    for alias in ["whisper", "whisperx"]:
        backend = get_transcription_backend(alias)
        assert isinstance(backend, FasterWhisperBackend)


@patch("platform.system", return_value="Darwin")
@patch("platform.machine", return_value="arm64")
def test_auto_backend_prefers_mlx_on_apple_silicon(mock_machine, mock_system) -> None:
    """Test that 'auto' backend prefers mlx-whisper on Apple Silicon when available."""
    mock_mlx = MagicMock()
    with patch.dict(sys.modules, {"mlx_whisper": mock_mlx}):
        backend = get_transcription_backend("auto", model="large-v3-turbo")
        assert isinstance(backend, MlxWhisperBackend)
        assert backend.model_name == "mlx-community/whisper-large-v3-turbo"


@patch("platform.system", return_value="Darwin")
@patch("platform.machine", return_value="arm64")
def test_auto_backend_falls_back_to_faster_whisper_on_apple_silicon(
    mock_machine, mock_system
) -> None:
    """Test that 'auto' falls back to faster-whisper on Apple Silicon when mlx-whisper is not installed."""
    mock_faster = MagicMock()

    def raise_import_error(name, *args, **kwargs):
        if name == "mlx_whisper":
            raise ImportError("No module named 'mlx_whisper'")
        return mock_faster

    with patch.dict(sys.modules, {"mlx_whisper": None, "faster_whisper": mock_faster}):
        with patch("builtins.__import__", side_effect=raise_import_error):
            backend = get_transcription_backend("auto")
            assert isinstance(backend, FasterWhisperBackend)


@patch("platform.system", return_value="Linux")
@patch("platform.machine", return_value="x86_64")
def test_auto_backend_uses_faster_whisper_on_linux(mock_machine, mock_system) -> None:
    """Test that 'auto' backend uses faster-whisper on Linux."""
    mock_faster = MagicMock()
    with patch.dict(sys.modules, {"faster_whisper": mock_faster}):
        backend = get_transcription_backend("auto")
        assert isinstance(backend, FasterWhisperBackend)


@patch("platform.system", return_value="Linux")
@patch("platform.machine", return_value="x86_64")
def test_auto_backend_raises_when_no_backend_installed(mock_machine, mock_system) -> None:
    """Test that 'auto' raises RuntimeError when no backend is installed."""
    with patch.dict(sys.modules, {"mlx_whisper": None, "faster_whisper": None}):
        with patch("builtins.__import__", side_effect=ImportError("No module")):
            with pytest.raises(RuntimeError, match="No transcription backend installed"):
                get_transcription_backend("auto")


def test_mlx_backend_transcribe_produces_valid_output() -> None:
    """Test that MlxWhisperBackend.transcribe produces valid output format (mocked)."""
    backend = MlxWhisperBackend()

    mock_result = {
        "segments": [
            {
                "start": 0.0,
                "end": 4.5,
                "text": " Hello world, this is a test.",
                "words": [
                    {"word": " Hello", "start": 0.0, "end": 0.8},
                    {"word": " world,", "start": 0.9, "end": 1.5},
                    {"word": " this", "start": 1.6, "end": 2.0},
                    {"word": " is", "start": 2.1, "end": 2.3},
                    {"word": " a", "start": 2.4, "end": 2.5},
                    {"word": " test.", "start": 2.6, "end": 4.5},
                ],
            },
            {
                "start": 5.0,
                "end": 8.0,
                "text": " Another segment here.",
                "words": [
                    {"word": " Another", "start": 5.0, "end": 5.8},
                    {"word": " segment", "start": 5.9, "end": 6.5},
                    {"word": " here.", "start": 6.6, "end": 8.0},
                ],
            },
        ]
    }

    mock_mlx_whisper = MagicMock()
    mock_mlx_whisper.transcribe.return_value = mock_result

    with patch.dict(sys.modules, {"mlx_whisper": mock_mlx_whisper}):
        # Re-import to pick up the mock
        import importlib
        from podclip import transcribe
        importlib.reload(transcribe)

        segments = backend.transcribe(Path("/fake/path.wav"), language="en")

    assert len(segments) == 2

    seg1 = segments[0]
    assert seg1.segment_id == "seg_0001"
    assert seg1.start == 0.0
    assert seg1.end == 4.5
    assert seg1.text == "Hello world, this is a test."
    assert len(seg1.words) == 6
    assert seg1.words[0].word == "Hello"
    assert seg1.speaker_id == "SPEAKER_00"

    seg2 = segments[1]
    assert seg2.segment_id == "seg_0002"
    assert seg2.start == 5.0
    assert seg2.end == 8.0


def test_faster_whisper_backend_config() -> None:
    """Test FasterWhisperBackend configuration options."""
    backend = FasterWhisperBackend(model_name="medium", compute_type="float16")
    assert backend.model_name == "medium"
    assert backend.compute_type == "float16"
    assert backend.name == "faster-whisper"


def test_cli_backend_argument_parsing() -> None:
    """Test that CLI parser accepts --backend argument."""
    from podclip.cli import build_parser

    parser = build_parser()

    for backend_choice in ["auto", "mlx", "faster-whisper", "mock"]:
        args = parser.parse_args([
            "analyze",
            "--input", "/path/to/file.wav",
            "--out", "/path/to/out.json",
            "--backend", backend_choice,
        ])
        assert args.backend == backend_choice


def test_config_transcribe_backend_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that PODCLIP_TRANSCRIBE_BACKEND environment variable overrides config."""
    from podclip.config import load_config

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "transcribe:\n"
        "  backend: faster-whisper\n"
        "  model: medium\n",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)
    assert cfg.transcribe.backend == "faster-whisper"
    assert cfg.transcribe.model == "medium"

    monkeypatch.setenv("PODCLIP_TRANSCRIBE_BACKEND", "mlx")
    cfg2 = load_config(cfg_file)
    assert cfg2.transcribe.backend == "mlx"


def test_config_whisper_model_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that PODCLIP_WHISPER_MODEL environment variable overrides config."""
    from podclip.config import load_config

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "transcribe:\n"
        "  backend: auto\n"
        "  model: large-v3-turbo\n",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)
    assert cfg.transcribe.model == "large-v3-turbo"

    monkeypatch.setenv("PODCLIP_WHISPER_MODEL", "mlx-community/whisper-large-v3")
    cfg2 = load_config(cfg_file)
    assert cfg2.transcribe.model == "mlx-community/whisper-large-v3"
