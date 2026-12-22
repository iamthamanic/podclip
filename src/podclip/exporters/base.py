"""Base Exporter interface for Podclip."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import PodclipConfig
from ..manifest import ClipManifest


@dataclass
class ExportResult:
    mode: str
    out_dir: Path
    exported_clips: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)


class Exporter(ABC):
    name: str

    @abstractmethod
    def export(
        self,
        manifest: ClipManifest,
        media_path: Path | None,
        out_dir: Path,
        *,
        config: PodclipConfig,
        clip_ids: list[str] | None = None,
        only_approved: bool = False,
        max_clips: int = 0,
        **kwargs: Any,
    ) -> ExportResult:
        """Export selected clips from a ClipManifest into out_dir."""
