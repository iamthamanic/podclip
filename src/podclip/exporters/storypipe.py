"""StoryPipe v3 Exporter (v1, fully implemented).

Uses each line's spoken character (falling back to role / speaker_name) for StoryPipe cast binding,
while recording real speaker_id + speaker_name provenance in metadata.json and voice approval notes.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import PodclipConfig
from ..ingest import slugify_id
from ..manifest import ClipCandidate, ClipLine, ClipManifest
from .base import ExportResult, Exporter

DEFAULT_ACTOR_SLOTS: list[tuple[str, list[float]]] = [
    ("three_quarter_right", [0.28, 0.82]),
    ("three_quarter_left", [0.72, 0.82]),
    ("front", [0.50, 0.80]),
    ("profile_right", [0.18, 0.84]),
    ("profile_left", [0.82, 0.84]),
]


def _cut_wav_take(
    media_path: Path,
    out_wav: Path,
    *,
    start: float,
    end: float,
    sample_rate: int = 48000,
) -> Path:
    """Slice a single dialogue line from source media into canonical PCM16 mono WAV."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    safe_start = max(0.0, float(start))
    safe_end = max(safe_start + 0.05, float(end))
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{safe_start:.3f}",
            "-to",
            f"{safe_end:.3f}",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg WAV slice failed for {out_wav.name}: {proc.stderr.strip()[-400:]}")
    return out_wav


def _bcp47(lang: str) -> str:
    low = (lang or "de").strip().lower()
    if "-" in low:
        parts = low.split("-", 1)
        return f"{parts[0]}-{parts[1].upper()}"
    if low == "de":
        return "de-DE"
    if low == "en":
        return "en-US"
    return low


class StoryPipeExporter(Exporter):
    name = "storypipe"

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
        if media_path is None or not Path(media_path).is_file():
            raise FileNotFoundError(
                "StoryPipe export requires a local source audio/video file (--media) to slice per-line WAV takes."
            )
        src_media = Path(media_path).resolve()
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        selected = self._select_clips(manifest, clip_ids=clip_ids, only_approved=only_approved, max_clips=max_clips)
        result = ExportResult(mode=self.name, out_dir=out_root)

        for clip in selected:
            try:
                clip_info = self._export_single_clip(manifest, clip, src_media, out_root, config)
            except ValueError as exc:
                # In multi-clip batch exports, skip all-OOC clips instead of aborting the entire batch.
                if len(selected) > 1 and "no exportable lines" in str(exc):
                    continue
                raise
            result.exported_clips.append(clip_info)
            result.artifacts.extend(clip_info["artifacts"])

        return result

    @staticmethod
    def _select_clips(
        manifest: ClipManifest,
        *,
        clip_ids: list[str] | None,
        only_approved: bool,
        max_clips: int = 0,
    ) -> list[ClipCandidate]:
        clips = list(manifest.clips)
        if clip_ids:
            wanted = set(clip_ids)
            clips = [c for c in clips if c.clip_id in wanted]
        elif only_approved:
            clips = [c for c in clips if c.status == "approved"]
        if max_clips and max_clips > 0:
            clips = sorted(clips, key=lambda c: c.score, reverse=True)[:max_clips]
        return clips

    def _export_single_clip(
        self,
        manifest: ClipManifest,
        clip: ClipCandidate,
        src_media: Path,
        out_root: Path,
        config: PodclipConfig,
    ) -> dict[str, Any]:
        sp_cfg = config.storypipe
        is_talk = manifest.metadata.get("podcast_mode") == "talk"
        exclude_ooc = False if is_talk else sp_cfg.exclude_ooc
        ordered_lines: list[ClipLine] = clip.ordered_lines(exclude_ooc=exclude_ooc)
        if not ordered_lines:
            raise ValueError(f"Clip {clip.clip_id} has no exportable lines (after OOC filtering).")

        clip_slug = slugify_id(f"{manifest.source.episode_id}_{clip.clip_id}")
        clip_dir = out_root / clip_slug
        takes_dir = clip_dir / "takes"
        voices_dir = clip_dir / "registry" / "voices"
        takes_dir.mkdir(parents=True, exist_ok=True)
        voices_dir.mkdir(parents=True, exist_ok=True)

        artifacts: list[str] = []
        lang_tag = _bcp47(manifest.source.language)

        cast: dict[str, dict[str, Any]] = {}
        takes_by_voice: dict[str, dict[str, str]] = {}
        voice_display: dict[str, str] = {}
        voice_real_speakers: dict[str, set[str]] = {}
        actors: list[dict[str, Any]] = []
        plan_lines: list[dict[str, Any]] = []
        plan_shots: list[dict[str, Any]] = []
        line_provenance: list[dict[str, Any]] = []

        char_order: list[str] = []
        for idx, ln in enumerate(ordered_lines, start=1):
            character = ln.effective_character
            char_slug = slugify_id(character.lower())
            voice_id = slugify_id(f"import_{char_slug}")

            if character not in cast:
                char_order.append(character)
                rig_cfg = sp_cfg.role_rigs.get(character) or {
                    "rig": slugify_id(f"{char_slug}_rig"),
                    "species": "human",
                }
                cast[character] = {
                    "rig": slugify_id(rig_cfg["rig"]),
                    "species": rig_cfg.get("species", "human"),
                    "voice_profile": voice_id,
                }
                takes_by_voice[voice_id] = {}
                voice_display[voice_id] = f"{character} (Podclip Import)"
                voice_real_speakers[voice_id] = set()

            voice_real_speakers[voice_id].add(f"{ln.speaker_name} [{ln.speaker_id}]")

            sp_line_id = slugify_id(ln.line_id or f"L{idx:03d}")
            wav_rel = f"takes/{sp_line_id}.wav"
            wav_abs = clip_dir / wav_rel
            _cut_wav_take(
                src_media,
                wav_abs,
                start=ln.start,
                end=ln.end,
                sample_rate=sp_cfg.sample_rate,
            )
            takes_by_voice[voice_id][sp_line_id] = wav_rel
            artifacts.append(str(wav_abs))

            plan_lines.append(
                {
                    "id": sp_line_id,
                    "speaker": character,
                    "text": ln.text.strip(),
                    "performance": ln.performance or "neutral",
                }
            )
            plan_shots.append(
                {
                    "id": f"S{idx:03d}",
                    "line_id": sp_line_id,
                    "camera": sp_cfg.default_camera,
                    "focus": character,
                    "transition": "hard_cut",
                }
            )
            line_provenance.append(
                {
                    "line_id": sp_line_id,
                    "speaker_id": ln.speaker_id,
                    "speaker_name": ln.speaker_name,
                    "character": character,
                    "role": ln.role,
                    "is_cold_open": ln.is_cold_open,
                    "wav": wav_rel,
                }
            )

        for r_idx, character in enumerate(char_order):
            view, pos = DEFAULT_ACTOR_SLOTS[r_idx % len(DEFAULT_ACTOR_SLOTS)]
            actors.append(
                {
                    "id": slugify_id(f"actor_{character.lower()}"),
                    "role": character,
                    "view": view,
                    "position": pos,
                    "scale": 1.0,
                }
            )

        episode_plan: dict[str, Any] = {
            "schema_version": "3.3",
            "kind": "storypipe.episode_plan",
            "episode_id": clip_slug,
            "title": clip.title,
            "language": lang_tag,
            "status": "draft",
            "notes": [clip.reason] if clip.reason else [],
            "cast": cast,
            "blocks": [
                {
                    "id": "B01_main",
                    "background": {
                        "id": slugify_id(sp_cfg.default_background),
                        "view": "establishing",
                    },
                    "direction": (
                        f"Podclip export ({'with Cold-Open' if clip.cold_open else 'standard'}). "
                        f"Source episode: {manifest.source.episode_id}"
                    ),
                    "actors": actors,
                    "lines": plan_lines,
                    "shots": plan_shots,
                }
            ],
        }

        plan_path = clip_dir / "episode.plan.json"
        plan_path.write_text(
            json.dumps(episode_plan, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        artifacts.append(str(plan_path))

        now_utc = datetime.now(timezone.utc).isoformat()
        voice_files: list[str] = []
        for voice_id, takes_map in takes_by_voice.items():
            real_spks = ", ".join(sorted(voice_real_speakers[voice_id]))
            voice_entry = {
                "schema_version": "1.0",
                "kind": "storypipe.voice",
                "voice_id": voice_id,
                "version": 1,
                "display_name": voice_display[voice_id],
                "provider": "import",
                "language": lang_tag,
                "approval": {
                    "status": "approved",
                    "by": "podclip",
                    "at": now_utc,
                    "note": (
                        f"Auto-generated import takes from {manifest.source.episode_id}/{clip.clip_id} "
                        f"(real speaker(s): {real_spks})"
                    ),
                },
                "provider_config": {
                    "takes": takes_map,
                },
                "created_utc": now_utc,
                "updated_utc": now_utc,
            }
            v_path = voices_dir / f"{voice_id}.json"
            v_path.write_text(
                json.dumps(voice_entry, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            voice_files.append(str(v_path))
            artifacts.append(str(v_path))

        meta = {
            "mode": self.name,
            "episode_id": manifest.source.episode_id,
            "campaign_id": manifest.campaign_id,
            "podcast_mode": manifest.metadata.get("podcast_mode", "roleplay"),
            "clip_id": clip.clip_id,
            "title": clip.title,
            "score": clip.score,
            "reason": clip.reason,
            "has_cold_open": clip.cold_open is not None,
            "cast_map": manifest.cast_map,
            "line_provenance": line_provenance,
            "episode_plan_path": str(plan_path),
            "voice_registry_paths": voice_files,
            "tags": clip.metadata.get("tags", []),
            "caption_copy": clip.metadata.get("caption_copy", ""),
        }
        meta_path = clip_dir / "metadata.json"
        meta_path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        artifacts.append(str(meta_path))

        return {
            "clip_id": clip.clip_id,
            "clip_dir": str(clip_dir),
            "episode_plan_path": str(plan_path),
            "voice_registry_paths": voice_files,
            "metadata_path": str(meta_path),
            "line_count": len(plan_lines),
            "artifacts": artifacts,
        }
