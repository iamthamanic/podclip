"""Pluggable exporter registry (v1: storypipe, v2 interface: video_clip)."""
from __future__ import annotations

from .base import ExportResult, Exporter
from .storypipe import StoryPipeExporter
from .video_clip import VideoClipExporter

__all__ = [
    "Exporter",
    "ExportResult",
    "StoryPipeExporter",
    "VideoClipExporter",
    "get_exporter",
]


def get_exporter(mode: str) -> Exporter:
    key = mode.lower().strip()
    if key == "storypipe":
        return StoryPipeExporter()
    if key in {"video_clip", "video-clip", "video"}:
        return VideoClipExporter()
    raise ValueError(f"Unknown export mode: {mode!r}. Expected 'storypipe' or 'video_clip'.")
