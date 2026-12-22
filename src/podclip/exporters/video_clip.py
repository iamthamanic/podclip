"""Video Clip Exporter (v2 interface + StoryPipe word-chunk captions + visual_cues + speaker provenance)."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..captions import build_caption_chunks, chunks_to_srt
from ..config import PodclipConfig
from ..ingest import slugify_id
from ..manifest import ClipCandidate, ClipManifest
from .base import ExportResult, Exporter


class VideoClipExporter(Exporter):
    name = "video_clip"

    def export(
        self,
        manifest: ClipManifest,
        media_path: Path | None,
        out_dir: Path,
        *,
        config: PodclipConfig,
        clip_ids: list[str] | None = None,
        only_approved: bool = False,
        render: bool = False,
        **kwargs: Any,
    ) -> ExportResult:
        if render:
            raise NotImplementedError(
                "9:16 video rendering with crop/face-tracking is planned for Podclip v2. "
                "Run without --render to generate captions, visual_cues, video_clip_plan.json, and metadata.json."
            )

        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        clips = manifest.clips
        if clip_ids:
            wanted = set(clip_ids)
            clips = [c for c in clips if c.clip_id in wanted]
        elif only_approved:
            clips = [c for c in clips if c.status == "approved"]

        vc_cfg = config.video_clip
        cap_cfg = {
            "chunk_words": vc_cfg.chunk_words,
            "max_lines": vc_cfg.max_lines,
            "max_chars_per_line": vc_cfg.max_chars_per_line,
        }

        result = ExportResult(mode=self.name, out_dir=out_root)
        for clip in clips:
            clip_info = self._export_clip_plan(manifest, clip, media_path, out_root, vc_cfg, cap_cfg)
            result.exported_clips.append(clip_info)
            result.artifacts.extend(clip_info["artifacts"])
        return result

    def _export_clip_plan(
        self,
        manifest: ClipManifest,
        clip: ClipCandidate,
        media_path: Path | None,
        out_root: Path,
        vc_cfg,
        cap_cfg: dict[str, Any],
    ) -> dict[str, Any]:
        clip_slug = slugify_id(f"{manifest.source.episode_id}_{clip.clip_id}")
        clip_dir = out_root / clip_slug
        clip_dir.mkdir(parents=True, exist_ok=True)

        ordered_lines = clip.ordered_lines(exclude_ooc=False)
        chunks = build_caption_chunks(ordered_lines, cap_config=cap_cfg, rebase_to_zero=True)

        captions_json_path = clip_dir / "captions.json"
        captions_json_path.write_text(
            json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        captions_srt_path = clip_dir / "captions.srt"
        captions_srt_path.write_text(chunks_to_srt(chunks), encoding="utf-8")

        visual_cues_data = [asdict(vc) for vc in clip.visual_cues]
        planned_mp4_path = clip_dir / f"{clip_slug}.mp4"
        line_provenance = [
            {
                "line_id": ln.line_id,
                "speaker_id": ln.speaker_id,
                "speaker_name": ln.speaker_name,
                "character": ln.effective_character,
                "role": ln.role,
            }
            for ln in ordered_lines
        ]

        plan = {
            "schema_version": "1.0",
            "mode": self.name,
            "status": "plan_only_v2_pending",
            "campaign_id": manifest.campaign_id,
            "podcast_mode": manifest.metadata.get("podcast_mode", "roleplay"),
            "aspect_ratio": vc_cfg.aspect_ratio,
            "resolution": {"width": vc_cfg.width, "height": vc_cfg.height},
            "source_media": str(media_path) if media_path else manifest.source.media_url,
            "planned_output_mp4": str(planned_mp4_path),
            "segments": [asdict(s) for s in clip.segments],
            "has_cold_open": clip.cold_open is not None,
            "visual_cues": visual_cues_data,
            "cast_map": manifest.cast_map,
            "line_provenance": line_provenance,
            "captions_json": str(captions_json_path),
            "captions_srt": str(captions_srt_path),
        }
        plan_path = clip_dir / "video_clip_plan.json"
        plan_path.write_text(
            json.dumps(plan, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        metadata = {
            "mode": self.name,
            "episode_id": manifest.source.episode_id,
            "campaign_id": manifest.campaign_id,
            "podcast_mode": manifest.metadata.get("podcast_mode", "roleplay"),
            "clip_id": clip.clip_id,
            "title": clip.title,
            "score": clip.score,
            "reason": clip.reason,
            "tags": clip.metadata.get("tags", []),
            "caption_copy": clip.metadata.get("caption_copy", ""),
            "cast_map": manifest.cast_map,
            "line_provenance": line_provenance,
            "visual_cues": visual_cues_data,
            "planned_output_mp4": str(planned_mp4_path),
            "captions_srt": str(captions_srt_path),
            "captions_json": str(captions_json_path),
        }
        meta_path = clip_dir / "metadata.json"
        meta_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        artifacts = [
            str(captions_json_path),
            str(captions_srt_path),
            str(plan_path),
            str(meta_path),
        ]
        return {
            "clip_id": clip.clip_id,
            "clip_dir": str(clip_dir),
            "video_clip_plan_path": str(plan_path),
            "metadata_path": str(meta_path),
            "caption_chunk_count": len(chunks),
            "visual_cue_count": len(visual_cues_data),
            "artifacts": artifacts,
        }
