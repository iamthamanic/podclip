"""Tests for fast pipeline optimizations: YouTube transcripts, section downloads, hardware encoding, parallel processing."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import sys

import pytest

from podclip.config import (
    CropConfig,
    CropMode,
    FastModeConfig,
    PodclipConfig,
    TranscriptSource,
    VideoClipConfig,
    VideoEncoder,
    load_config,
)
from podclip.manifest import WordTiming
from podclip.transcribe import TranscriptSegment


class TestYouTubeTranscript:
    """Tests for YouTube transcript fast-path."""

    def test_parse_vtt_basic(self, tmp_path: Path) -> None:
        """Test basic VTT subtitle parsing."""
        from podclip.youtube_transcript import _parse_vtt_file
        
        vtt_content = """WEBVTT

00:00:01.000 --> 00:00:04.000
Hello world, this is a test.

00:00:05.000 --> 00:00:08.500
Another line of subtitles here.
"""
        vtt_file = tmp_path / "test.vtt"
        vtt_file.write_text(vtt_content)
        
        segments = _parse_vtt_file(vtt_file)
        
        assert len(segments) == 2
        assert segments[0].start == 1.0
        assert segments[0].end == 4.0
        assert "Hello world" in segments[0].text
        assert len(segments[0].words) > 0
        assert segments[1].start == 5.0
        assert segments[1].end == 8.5

    def test_parse_vtt_with_tags(self, tmp_path: Path) -> None:
        """Test VTT parsing with HTML-style tags (which should be stripped)."""
        from podclip.youtube_transcript import _parse_vtt_file
        
        vtt_content = """WEBVTT

00:00:01.000 --> 00:00:04.000
<c>Hello</c> <c>world</c>
"""
        vtt_file = tmp_path / "test.vtt"
        vtt_file.write_text(vtt_content)
        
        segments = _parse_vtt_file(vtt_file)
        
        assert len(segments) == 1
        assert segments[0].text == "Hello world"

    def test_parse_json3_basic(self, tmp_path: Path) -> None:
        """Test YouTube JSON3 subtitle format parsing."""
        from podclip.youtube_transcript import _parse_json3_file
        
        json3_content = {
            "events": [
                {
                    "tStartMs": 1000,
                    "dDurationMs": 3000,
                    "segs": [{"utf8": "Hello "}, {"utf8": "world", "tOffsetMs": 500}],
                },
                {
                    "tStartMs": 5000,
                    "dDurationMs": 3500,
                    "segs": [{"utf8": "Another line"}],
                },
            ]
        }
        json3_file = tmp_path / "test.json3"
        json3_file.write_text(json.dumps(json3_content))
        
        segments = _parse_json3_file(json3_file)
        
        assert len(segments) == 2
        assert segments[0].start == 1.0
        assert segments[0].end == 4.0
        assert "Hello world" in segments[0].text
        assert segments[1].start == 5.0

    @patch("podclip.youtube_transcript.shutil.which")
    @patch("podclip.youtube_transcript.subprocess.run")
    def test_fetch_youtube_subtitles_not_found(
        self, mock_run: MagicMock, mock_which: MagicMock
    ) -> None:
        """Test graceful handling when no subtitles available."""
        from podclip.youtube_transcript import fetch_youtube_subtitles
        
        mock_which.return_value = "/usr/bin/yt-dlp"
        # Simulate yt-dlp returning no subtitles
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=json.dumps({"subtitles": {}, "automatic_captions": {}}),
        )
        
        result = fetch_youtube_subtitles("https://www.youtube.com/watch?v=test123", language="de")
        
        assert result.source == "none"
        assert len(result.segments) == 0

    def test_merge_youtube_and_whisper_segments(self) -> None:
        """Test merging YouTube and Whisper segments."""
        from podclip.youtube_transcript import merge_youtube_and_whisper_segments
        
        youtube_segments = [
            TranscriptSegment(
                segment_id="seg_0001", start=0.0, end=5.0, text="YouTube segment one", words=[]
            ),
            TranscriptSegment(
                segment_id="seg_0002", start=10.0, end=15.0, text="YouTube segment two", words=[]
            ),
            TranscriptSegment(
                segment_id="seg_0003", start=20.0, end=25.0, text="YouTube segment three", words=[]
            ),
        ]
        
        whisper_segments = {
            (10.0, 15.0): [
                TranscriptSegment(
                    segment_id="whisper_001",
                    start=10.5,
                    end=14.5,
                    text="Whisper more accurate",
                    words=[
                        WordTiming(word="Whisper", start=10.5, end=11.5),
                        WordTiming(word="more", start=11.5, end=12.5),
                        WordTiming(word="accurate", start=12.5, end=14.5),
                    ],
                )
            ]
        }
        
        merged = merge_youtube_and_whisper_segments(
            youtube_segments, whisper_segments, [(10.0, 15.0)]
        )
        
        # Should have 3 segments: 2 from YouTube + 1 from Whisper
        assert len(merged) == 3
        # Verify Whisper segment replaced YouTube segment
        whisper_seg = [s for s in merged if "Whisper" in s.text]
        assert len(whisper_seg) == 1
        assert len(whisper_seg[0].words) == 3


class TestSectionDownloads:
    """Tests for clip-only video downloads."""

    def test_compute_section_time_offset(self) -> None:
        """Test timestamp adjustment for section-downloaded video."""
        from podclip.ingest import compute_section_time_offset
        
        # Sections: 10-20 and 30-40 were downloaded
        sections = [(10.0, 20.0), (30.0, 40.0)]
        
        # Time in first section (original: 15s) should map to 5s
        assert compute_section_time_offset(15.0, sections) == 5.0
        
        # Time at start of first section
        assert compute_section_time_offset(10.0, sections) == 0.0
        
        # Time at end of first section
        assert compute_section_time_offset(20.0, sections) == 10.0
        
        # Time in second section (original: 35s) should map to 15s
        # (10s from first section + 5s into second section)
        assert compute_section_time_offset(35.0, sections) == 15.0

    def test_compute_section_time_offset_no_sections(self) -> None:
        """Test that timestamps are unchanged when no sections specified."""
        from podclip.ingest import compute_section_time_offset
        
        assert compute_section_time_offset(15.0, []) == 15.0
        assert compute_section_time_offset(0.0, []) == 0.0

    def test_adjust_clip_timestamps_for_sections(self) -> None:
        """Test adjusting clip data timestamps for section downloads."""
        from podclip.ingest import adjust_clip_timestamps_for_sections
        
        sections = [(10.0, 20.0)]
        clips = [
            {"start": 12.0, "end": 18.0, "title": "Test clip"},
        ]
        
        adjusted = adjust_clip_timestamps_for_sections(clips, sections)
        
        assert adjusted[0]["start"] == 2.0  # 12 - 10
        assert adjusted[0]["end"] == 8.0  # 18 - 10


class TestHardwareEncoding:
    """Tests for hardware encoding detection."""

    @patch("podclip.hardware_encode.shutil.which")
    @patch("podclip.hardware_encode.subprocess.run")
    @patch("podclip.hardware_encode.platform.system")
    @patch("podclip.hardware_encode.platform.machine")
    def test_detect_videotoolbox_on_apple_silicon(
        self,
        mock_machine: MagicMock,
        mock_system: MagicMock,
        mock_run: MagicMock,
        mock_which: MagicMock,
    ) -> None:
        """Test VideoToolbox detection on Apple Silicon Mac."""
        from podclip.hardware_encode import detect_available_encoders
        
        # Clear the cache
        detect_available_encoders.cache_clear()
        
        mock_which.return_value = "/usr/local/bin/ffmpeg"
        mock_system.return_value = "Darwin"
        mock_machine.return_value = "arm64"
        mock_run.return_value = MagicMock(
            returncode=0, stdout="h264_videotoolbox some encoder info"
        )
        
        encoders = detect_available_encoders()
        
        assert "h264_videotoolbox" in encoders
        assert "libx264" in encoders

    @patch("podclip.hardware_encode.shutil.which")
    @patch("podclip.hardware_encode.subprocess.run")
    @patch("podclip.hardware_encode.platform.system")
    def test_detect_libx264_fallback_on_linux(
        self,
        mock_system: MagicMock,
        mock_run: MagicMock,
        mock_which: MagicMock,
    ) -> None:
        """Test libx264 fallback on Linux without hardware encoders."""
        from podclip.hardware_encode import detect_available_encoders
        
        # Clear the cache
        detect_available_encoders.cache_clear()
        
        mock_which.return_value = "/usr/bin/ffmpeg"
        mock_system.return_value = "Linux"
        mock_run.return_value = MagicMock(returncode=0, stdout="libx264 encoder")
        
        encoders = detect_available_encoders()
        
        assert "libx264" in encoders

    def test_build_encoder_args(self) -> None:
        """Test building ffmpeg encoder arguments."""
        from podclip.hardware_encode import ENCODER_CONFIGS, build_encoder_args
        
        # Test libx264 config
        args = build_encoder_args(ENCODER_CONFIGS["libx264"])
        
        assert "-c:v" in args
        assert "libx264" in args
        assert "-preset" in args
        assert "-crf" in args
        assert "-pix_fmt" in args

    def test_is_apple_silicon(self) -> None:
        """Test Apple Silicon detection helper."""
        from podclip.hardware_encode import is_apple_silicon
        
        # This just verifies the function runs without error
        result = is_apple_silicon()
        assert isinstance(result, bool)


class TestCropPresets:
    """Tests for crop mode presets and strided detection."""

    def test_crop_mode_enum_values(self) -> None:
        """Test that all crop mode values are valid."""
        valid_modes: list[CropMode] = ["active_speaker", "center", "left", "right", "custom"]
        for mode in valid_modes:
            # Just verify they're valid string literals
            assert isinstance(mode, str)

    def test_build_preset_crop_plan_center(self) -> None:
        """Test center crop preset."""
        with patch.dict("sys.modules", {"cv2": MagicMock()}):
            import sys
            mock_cv2 = sys.modules["cv2"]
            mock_cap = MagicMock()
            mock_cap.isOpened.return_value = True
            mock_cap.get.side_effect = lambda x: {3: 1920, 4: 1080, 5: 30.0, 7: 900}.get(x, 0)
            mock_cv2.VideoCapture.return_value = mock_cap
            mock_cv2.CAP_PROP_FRAME_WIDTH = 3
            mock_cv2.CAP_PROP_FRAME_HEIGHT = 4
            mock_cv2.CAP_PROP_FPS = 5
            mock_cv2.CAP_PROP_FRAME_COUNT = 7
            
            # Import after patching cv2
            from podclip.active_speaker import build_preset_crop_plan
            
            plan = build_preset_crop_plan(
                Path("/fake/video.mp4"), crop_mode="center", target_width=1080, target_height=1920
            )
            
            assert plan.detector_backend == "preset"
            assert len(plan.crop_intervals) == 1
            assert plan.crop_intervals[0].reason == "preset_center"
            # Center crop should be in the middle
            assert plan.crop_intervals[0].crop_x >= 0

    def test_temporal_smoothing(self) -> None:
        """Test temporal smoothing merges short intervals."""
        from podclip.active_speaker import CropInterval, apply_temporal_smoothing
        
        intervals = [
            CropInterval(start=0.0, end=1.0, crop_x=100, crop_y=0, crop_w=608, crop_h=1080),
            CropInterval(start=1.0, end=1.05, crop_x=105, crop_y=0, crop_w=608, crop_h=1080),  # Very short
            CropInterval(start=1.05, end=5.0, crop_x=100, crop_y=0, crop_w=608, crop_h=1080),
        ]
        
        smoothed = apply_temporal_smoothing(intervals, smoothing_frames=3, fps=30.0)
        
        # Short interval should be merged
        assert len(smoothed) < len(intervals)


class TestParallelBatch:
    """Tests for parallel batch processing."""

    def test_pipeline_stats(self) -> None:
        """Test PipelineStats tracking."""
        from podclip.parallel_batch import PipelineStats
        import time
        
        stats = PipelineStats(total_episodes=10)
        stats.start_time = time.time() - 10  # Started 10 seconds ago
        stats.completed = 5
        
        assert stats.elapsed_seconds >= 10
        assert stats.episodes_per_second > 0
        assert stats.seconds_per_episode > 0

    def test_episode_task_status(self) -> None:
        """Test EpisodeTask status transitions."""
        from podclip.parallel_batch import EpisodeTask, StageStatus
        
        task = EpisodeTask(
            video_id="test123", video_url="https://youtube.com/watch?v=test123", video_title="Test"
        )
        
        assert task.status == StageStatus.PENDING
        task.status = StageStatus.DISCOVERING
        assert task.status == StageStatus.DISCOVERING
        task.status = StageStatus.COMPLETED
        assert task.status == StageStatus.COMPLETED

    def test_parallel_llm_processor_sequential(self) -> None:
        """Test ParallelLLMProcessor with concurrency=1 (sequential)."""
        from podclip.parallel_batch import ParallelLLMProcessor
        
        processor = ParallelLLMProcessor(concurrency=1)
        
        chunks = [
            ("task_1", "type", "system", "user1", None),
            ("task_2", "type", "system", "user2", None),
        ]
        
        results = processor.process_chunks(
            chunks, lambda sys, usr: {"response": usr}
        )
        
        assert len(results) == 2
        assert results[0]["response"] == "user1"
        assert results[1]["response"] == "user2"

    def test_parallel_llm_processor_concurrent(self) -> None:
        """Test ParallelLLMProcessor with concurrency > 1."""
        from podclip.parallel_batch import ParallelLLMProcessor
        
        processor = ParallelLLMProcessor(concurrency=2)
        
        chunks = [
            ("task_1", "type", "system", "user1", None),
            ("task_2", "type", "system", "user2", None),
            ("task_3", "type", "system", "user3", None),
        ]
        
        results = processor.process_chunks(
            chunks, lambda sys, usr: {"response": usr}
        )
        
        assert len(results) == 3


class TestConfigFastMode:
    """Tests for fast mode configuration."""

    def test_fast_mode_config_defaults(self) -> None:
        """Test FastModeConfig default values."""
        cfg = FastModeConfig()
        
        assert cfg.transcript_source == "auto"
        assert cfg.section_download is True
        assert cfg.whisper_clips_only is True
        assert cfg.llm_concurrency == 1
        assert cfg.discovery_workers == 3
        assert cfg.download_workers == 2

    def test_video_clip_config_new_fields(self) -> None:
        """Test VideoClipConfig has new hardware/crop fields."""
        cfg = VideoClipConfig()
        
        assert cfg.video_encoder == "auto"
        assert cfg.render_workers == 0
        assert cfg.crop_mode == "active_speaker"
        assert cfg.frame_stride == 1
        assert cfg.detection_scale == 0.5
        assert cfg.temporal_smoothing_frames == 3

    def test_podclip_config_includes_fast_mode(self) -> None:
        """Test PodclipConfig includes fast_mode and crop configs."""
        cfg = PodclipConfig()
        
        assert hasattr(cfg, "fast_mode")
        assert hasattr(cfg, "crop")
        assert isinstance(cfg.fast_mode, FastModeConfig)
        assert isinstance(cfg.crop, CropConfig)

    def test_load_config_fast_mode_from_yaml(self, tmp_path: Path) -> None:
        """Test loading fast_mode config from YAML."""
        config_yaml = """
fast_mode:
  transcript_source: youtube
  section_download: false
  llm_concurrency: 3
  discovery_workers: 5

video_clip:
  video_encoder: videotoolbox
  render_workers: 4
  crop_mode: center
  frame_stride: 5
"""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(config_yaml)
        
        cfg = load_config(config_file)
        
        assert cfg.fast_mode.transcript_source == "youtube"
        assert cfg.fast_mode.section_download is False
        assert cfg.fast_mode.llm_concurrency == 3
        assert cfg.fast_mode.discovery_workers == 5
        assert cfg.video_clip.video_encoder == "videotoolbox"
        assert cfg.video_clip.render_workers == 4
        assert cfg.video_clip.crop_mode == "center"
        assert cfg.video_clip.frame_stride == 5


class TestCLIFastModeArgs:
    """Tests for new CLI arguments."""

    def test_youtube_batch_fast_mode_args(self) -> None:
        """Test youtube-batch command accepts fast mode arguments."""
        from podclip.cli import build_parser
        
        parser = build_parser()
        args = parser.parse_args([
            "youtube-batch",
            "--playlist", "https://www.youtube.com/playlist?list=test",
            "--out-dir", "/tmp/out",
            "--fast-youtube",
            "--transcript-source", "youtube",
            "--discovery-workers", "5",
            "--download-workers", "3",
            "--render-workers", "4",
            "--llm-concurrency", "2",
            "--video-encoder", "videotoolbox",
            "--crop-mode", "center",
            "--frame-stride", "10",
        ])
        
        assert args.fast_youtube is True
        assert args.transcript_source == "youtube"
        assert args.discovery_workers == 5
        assert args.download_workers == 3
        assert args.render_workers == 4
        assert args.llm_concurrency == 2
        assert args.video_encoder == "videotoolbox"
        assert args.crop_mode == "center"
        assert args.frame_stride == 10

    def test_export_hardware_encoding_args(self) -> None:
        """Test export command accepts hardware encoding arguments."""
        from podclip.cli import build_parser
        
        parser = build_parser()
        args = parser.parse_args([
            "export",
            "--manifest", "/tmp/manifest.json",
            "--mode", "video_clip",
            "--out", "/tmp/out",
            "--render",
            "--video-encoder", "videotoolbox",
            "--render-workers", "4",
            "--crop-mode", "left",
            "--frame-stride", "5",
        ])
        
        assert args.video_encoder == "videotoolbox"
        assert args.render_workers == 4
        assert args.crop_mode == "left"
        assert args.frame_stride == 5
