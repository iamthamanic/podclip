"""StoryPipe v3 Exporter (v2, with GM Scene-Context & scene_brief.json handoff).

Uses each line's spoken character (falling back to role / speaker_name) for StoryPipe cast binding,
records real speaker_id + speaker_name provenance in metadata.json and voice approval notes,
and populates episode.plan.json + scene_brief.json from clip.scene_context so StoryPipe can build
scenes directly without guessing.
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import DEFAULT_STORYPIPE_PERFORMANCES, VALID_STORYPIPE_MODES, PodclipConfig
from ..ingest import slugify_id
from ..llm import STORYPIPE_ACTION_KINDS, STORYPIPE_DELIVERY_STYLES
from ..manifest import ClipCandidate, ClipLine, ClipManifest, SceneContext
from ..series_repo import apply_series_repo
from .base import ExportResult, Exporter

DEFAULT_ACTOR_SLOTS: list[tuple[str, list[float]]] = [
    ("three_quarter_right", [0.28, 0.82]),
    ("three_quarter_left", [0.72, 0.82]),
    ("front", [0.50, 0.80]),
    ("profile_right", [0.18, 0.84]),
    ("profile_left", [0.82, 0.84]),
]

OFFSCREEN_ROLE_NAMES: frozenset[str] = frozenset({
    "erzähler",
    "erzaehler",
    "spielleiter",
    "gm",
    "dm",
    "narrator",
})

SPEAKER_BADGE_COLORS: tuple[str, ...] = (
    "#3B82F6",
    "#E67E22",
    "#9B59B6",
    "#14B8A6",
    "#E11D48",
    "#22C55E",
)


def _is_offscreen_role(role: str) -> bool:
    return (role or "").strip().lower() in OFFSCREEN_ROLE_NAMES


def _build_source_edit(clip: ClipCandidate, ordered_lines: list[ClipLine]) -> dict[str, Any]:
    """Build a StoryPipe 0.9.0 split-screen source_edit block list from clip source ranges."""
    blocks: list[dict[str, Any]] = []
    if clip.segments:
        for idx, seg in enumerate(clip.segments, start=1):
            s_in = max(0.0, round(float(seg.start), 3))
            s_out = round(float(seg.end), 3)
            if s_out <= s_in:
                continue
            blocks.append(
                {
                    "id": f"B{idx:02d}_{slugify_id(seg.kind or 'main')}",
                    "source_in_s": s_in,
                    "source_out_s": s_out,
                    "crops": [{"at_s": 0.0, "x": 0, "y": 0, "w": 1080, "h": 960}],
                }
            )
    if not blocks:
        s_in = max(0.0, round(min(float(ln.start) for ln in ordered_lines), 3))
        s_out = max(s_in + 0.1, round(max(float(ln.end) for ln in ordered_lines), 3))
        blocks.append(
            {
                "id": "B01_main",
                "source_in_s": s_in,
                "source_out_s": s_out,
                "crops": [{"at_s": 0.0, "x": 0, "y": 0, "w": 1080, "h": 960}],
            }
        )
    return {
        "media": "episode",
        "crossfade_ms": 180,
        "hold_ms": 400,
        "blocks": blocks,
    }


def _build_splitscreen_scaffold(cast: dict[str, dict[str, Any]], sample_rate: int) -> dict[str, Any]:
    """Build a ready-to-adapt StoryPipe 0.9.0 splitscreen storypipe.project.json scaffold."""
    speakers: dict[str, dict[str, str]] = {}
    for idx, role in enumerate(cast.keys()):
        speakers[role] = {
            "label": role.upper(),
            "color": SPEAKER_BADGE_COLORS[idx % len(SPEAKER_BADGE_COLORS)],
        }
    return {
        "mode": "splitscreen",
        "format": {
            "width": 1080,
            "height": 1920,
            "animation_fps": 25,
            "delivery_fps": 25,
            "sample_rate": int(sample_rate),
        },
        "features": {"splitscreen": {"enabled": True}},
        "layout": {
            "id": "split_vertical",
            "regions": {
                "top": {"x": 0, "y": 0, "w": 1080, "h": 960, "kind": "cartoon", "canvas": [1240, 1100]},
                "bottom": {"x": 0, "y": 960, "w": 1080, "h": 960, "kind": "source_video"},
            },
            "seam": {"y": 958, "height": 4, "color": "#E6B84C"},
        },
        "source_edit": {
            "crossfade_ms": 180,
            "crossfade_curve": "triangle",
            "hold_ms": 400,
            "cartoon_crossfade_ms": 160,
        },
        "encode": {
            "crf": 18,
            "preset": "medium",
            "audio_bitrate": "192k",
            "phone": {"crf": 23, "audio_bitrate": "128k"},
        },
        "captions": {
            "style": "speaker_badge",
            "speakers": speakers,
        },
    }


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


def _lookup_role_rig(role: str, role_rigs: dict[str, dict[str, str]]) -> dict[str, str] | None:
    if not role or not role_rigs:
        return None
    if role in role_rigs:
        return role_rigs[role]
    low = role.strip().lower()
    for k, v in role_rigs.items():
        if k.strip().lower() == low:
            return v
    return None


def _action_id(raw: str, fallback_idx: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", (raw or "").strip()).strip("_.-")
    if not cleaned or not cleaned[0].isalnum():
        return f"B01.a{fallback_idx}"
    return cleaned[:96]


def _collect_known_cast_names(config: PodclipConfig, manifest: ClipManifest | None = None) -> set[str]:
    """Collect lowercase names & aliases of known player characters / series cast members."""
    names: set[str] = set()
    sp_cfg = config.storypipe

    def _add(val: Any) -> None:
        s = str(val or "").strip().lower()
        if s and s != "ooc" and not s.startswith("npc:"):
            names.add(s)

    for k in sp_cfg.role_rigs.keys():
        _add(k)
    for cname, info in (sp_cfg.character_notes or {}).items():
        if isinstance(info, dict) and str(info.get("role") or "").strip().lower() == "npc":
            continue
        _add(cname)
        if isinstance(info, dict):
            _add(info.get("name"))
            _add(info.get("character_id"))
            for alias in info.get("aliases") or []:
                _add(alias)
    for r in config.known_roles or []:
        _add(r)
    for camp in (config.campaigns or {}).values():
        for ch_name in (camp.cast or {}).values():
            _add(ch_name)
        for r in camp.extra_roles or []:
            _add(r)
    if manifest and manifest.cast_map:
        for meta in manifest.cast_map.values():
            if isinstance(meta, dict):
                _add(meta.get("character"))
    return names


def _build_scene_brief(
    *,
    manifest: ClipManifest,
    clip: ClipCandidate,
    sc: SceneContext | None,
    cast: dict[str, dict[str, Any]],
    bg_id: str,
    bg_view: str,
    config: PodclipConfig,
) -> dict[str, Any]:
    """Build a structured scene_brief.json handoff so StoryPipe knows every asset & staging detail."""
    sp_cfg = config.storypipe
    known_bg_set = {slugify_id(b.lower()) for b in sp_cfg.known_backgrounds if b}
    known_prop_set = {slugify_id(p.lower()) for p in sp_cfg.known_props if p}
    known_rig_set = {slugify_id(r.lower()) for r in sp_cfg.known_rigs if r}
    known_rig_roles_lower = {k.strip().lower() for k in sp_cfg.role_rigs.keys()}
    known_cast_names = _collect_known_cast_names(config, manifest)

    bg_exists = (bg_id in known_bg_set) or (sc.background_exists_in_library if sc is not None else False)
    bg_prompt = sc.background_prompt if sc is not None else ""

    speaking_roles = set(cast.keys())
    characters_and_states: list[dict[str, Any]] = []
    costume_overrides: list[dict[str, str]] = []
    non_speaking_npcs: list[dict[str, Any]] = []

    if sc and sc.characters_in_scene:
        for ch in sc.characters_in_scene:
            ch_dict = asdict(ch)
            rig_cfg = _lookup_role_rig(ch.name, sp_cfg.role_rigs)
            if rig_cfg:
                if rig_cfg.get("species"):
                    ch_dict["species"] = rig_cfg["species"]
                if rig_cfg.get("rig") and not ch_dict.get("rig_hint"):
                    ch_dict["rig_hint"] = slugify_id(rig_cfg["rig"])
            is_speaking = ch.name in speaking_roles
            ch_dict["speaking_in_clip"] = is_speaking
            ch_dict["rig_configured"] = ch.name.strip().lower() in known_rig_roles_lower
            characters_and_states.append(ch_dict)
            if ch.costume_override:
                costume_overrides.append(
                    {
                        "character": ch.name,
                        "costume_override": ch.costume_override,
                        "state": ch.state,
                    }
                )
            is_known_cast = (
                ch.name.strip().lower() in known_cast_names
                or (ch.role or "").strip().lower() in {"player_character", "gm", "dm", "narrator", "erzähler"}
            )
            if not is_speaking and not is_known_cast:
                non_speaking_npcs.append(
                    {
                        "name": ch.name,
                        "role": ch.role or "npc",
                        "species": ch.species or "human",
                        "state": ch.state,
                        "staging": ch.staging,
                    }
                )
    else:
        for role, cinfo in cast.items():
            characters_and_states.append(
                {
                    "name": role,
                    "role": "gm" if role.lower() in {"erzähler", "gm", "dm", "narrator"} else "player_character",
                    "rig_hint": cinfo["rig"],
                    "species": cinfo["species"],
                    "state": "",
                    "costume_override": "",
                    "staging": "",
                    "speaking_in_clip": True,
                    "rig_configured": role.strip().lower() in known_rig_roles_lower,
                }
            )

    props_list: list[dict[str, Any]] = []
    props_to_generate: list[dict[str, str]] = []
    props_to_reuse: list[str] = []
    if sc and sc.props_needed:
        for pr in sc.props_needed:
            pid = slugify_id(pr.id.lower())
            exists = pr.exists_in_library or (pid in known_prop_set)
            props_list.append(
                {
                    "id": pid,
                    "name": pr.name or pid,
                    "description": pr.description,
                    "holder": pr.holder,
                    "attach": pr.attach,
                    "exists_in_library": exists,
                    "action_needed": "reuse_existing" if exists else "generate_new",
                }
            )
            if exists:
                props_to_reuse.append(pid)
            else:
                props_to_generate.append(
                    {
                        "id": pid,
                        "name": pr.name or pid,
                        "description": pr.description,
                        "holder": pr.holder,
                    }
                )

    rigs_checklist = []
    for role, cinfo in cast.items():
        rig_id = slugify_id(cinfo["rig"].lower())
        rig_exists = rig_id in known_rig_set
        rig_cfg = _lookup_role_rig(role, sp_cfg.role_rigs) or {}
        entry: dict[str, Any] = {
            "character": role,
            "rig": cinfo["rig"],
            "species": cinfo["species"],
            "configured_in_podclip": role.strip().lower() in known_rig_roles_lower,
            "exists_in_library": rig_exists,
            "action_needed": "reuse_existing" if rig_exists else "generate_new",
        }
        if rig_cfg.get("voice_profile"):
            entry["series_voice_profile"] = rig_cfg["voice_profile"]
        rigs_checklist.append(entry)

    return {
        "schema_version": "1.0",
        "kind": "podclip.storypipe_scene_brief",
        "episode_id": manifest.source.episode_id,
        "clip_id": clip.clip_id,
        "series_repo": sp_cfg.series_repo,
        "title": clip.title,
        "score": clip.score,
        "summary": sc.summary if sc else (clip.reason or clip.title),
        "direction": sc.direction if sc else (clip.reason or clip.title),
        "mood": sc.mood if sc else "",
        "gm_context_excerpt": sc.gm_context_excerpt if sc else "",
        "source_window_seconds": sc.source_window if sc else None,
        "background": {
            "id": bg_id,
            "view": bg_view,
            "exists_in_library": bg_exists,
            "action_needed": "reuse_existing" if bg_exists else "generate_new",
            "generation_prompt": bg_prompt,
        },
        "characters_and_states": characters_and_states,
        "props_needed": props_list,
        "visual_beats": [asdict(b) for b in sc.visual_beats] if sc else [],
        "line_performances": (
            {lid: asdict(lp) for lid, lp in sc.line_performances.items()}
            if sc
            else {}
        ),
        "missing_assets_checklist": {
            "backgrounds_to_generate": (
                []
                if bg_exists
                else [{"id": bg_id, "view": bg_view, "generation_prompt": bg_prompt}]
            ),
            "backgrounds_to_reuse": [bg_id] if bg_exists else [],
            "rigs_to_verify_or_create": rigs_checklist,
            "costume_overrides_needed": costume_overrides,
            "props_to_generate": props_to_generate,
            "props_to_reuse": props_to_reuse,
            "non_speaking_npcs_or_creatures": non_speaking_npcs,
        },
    }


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
        series_repo: str | Path | None = None,
        **kwargs: Any,
    ) -> ExportResult:
        if series_repo:
            apply_series_repo(config, series_repo)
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
        sp_mode = (sp_cfg.mode or "cartoon").strip().lower()
        if sp_mode not in VALID_STORYPIPE_MODES:
            raise ValueError(
                f"Invalid StoryPipe mode {sp_mode!r}. Expected one of: {', '.join(sorted(VALID_STORYPIPE_MODES))}"
            )
        is_splitscreen = sp_mode == "splitscreen"
        is_talk = manifest.metadata.get("podcast_mode") == "talk"
        exclude_ooc = False if is_talk else sp_cfg.exclude_ooc
        ordered_lines: list[ClipLine] = clip.ordered_lines(exclude_ooc=exclude_ooc)
        if not ordered_lines:
            raise ValueError(f"Clip {clip.clip_id} has no exportable lines (after OOC filtering).")

        sc = clip.scene_context
        allowed_perfs = {
            p.strip().lower()
            for p in (sp_cfg.allowed_performances or list(DEFAULT_STORYPIPE_PERFORMANCES))
            if p
        }
        allowed_perfs.add("neutral")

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
        voice_performances: dict[str, set[str]] = {}
        actors: list[dict[str, Any]] = []
        actor_id_by_role: dict[str, str] = {}
        plan_lines: list[dict[str, Any]] = []
        plan_shots: list[dict[str, Any]] = []
        line_provenance: list[dict[str, Any]] = []

        # Map scene character metadata by lowercase name for quick lookup
        scene_char_by_name = {
            ch.name.strip().lower(): ch
            for ch in (sc.characters_in_scene if sc else [])
            if ch.name
        }

        char_order: list[str] = []
        for idx, ln in enumerate(ordered_lines, start=1):
            character = ln.effective_character
            char_slug = slugify_id(character.lower())
            voice_id = slugify_id(f"import_{char_slug}")

            if character not in cast:
                char_order.append(character)
                scene_ch = scene_char_by_name.get(character.lower())
                rig_cfg = _lookup_role_rig(character, sp_cfg.role_rigs) or {
                    "rig": (scene_ch.rig_hint if scene_ch and scene_ch.rig_hint else slugify_id(f"{char_slug}_rig")),
                    "species": (scene_ch.species if scene_ch and scene_ch.species else "human"),
                }
                cast[character] = {
                    "rig": slugify_id(rig_cfg["rig"]),
                    "species": rig_cfg.get("species", "human"),
                    "voice_profile": voice_id,
                    **({"offscreen": True} if (is_splitscreen and _is_offscreen_role(character)) else {}),
                }
                takes_by_voice[voice_id] = {}
                voice_display[voice_id] = f"{character} (Podclip Import)"
                voice_real_speakers[voice_id] = set()
                voice_performances[voice_id] = {"neutral"}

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

            # Resolve validated performance & delivery from SceneContext (falling back to ClipLine)
            lp = sc.line_performances.get(ln.line_id) if sc else None
            raw_perf = (lp.performance if lp else ln.performance) or "neutral"
            clean_perf = raw_perf.strip().lower()
            if clean_perf not in allowed_perfs:
                clean_perf = "neutral"
            voice_performances[voice_id].add(clean_perf)

            plan_line: dict[str, Any] = {
                "id": sp_line_id,
                "speaker": character,
                "text": ln.text.strip(),
                "performance": clean_perf,
            }
            if is_splitscreen:
                word_count = max(1, len(ln.text.strip().split()))
                plan_line["speaker_turns"] = [
                    {"speaker": character, "word_start": 0, "word_end": word_count}
                ]
            if lp and lp.delivery_style in STORYPIPE_DELIVERY_STYLES and lp.delivery_style != "normal":
                plan_line["delivery"] = {
                    "style": lp.delivery_style,
                    "intensity": round(max(0.0, min(1.0, float(lp.delivery_intensity))), 2),
                }
            plan_lines.append(plan_line)

            shot_entry: dict[str, Any] = {
                "id": f"S{idx:03d}",
                "line_id": sp_line_id,
                "camera": sp_cfg.default_camera,
                "focus": character,
                "transition": "hard_cut",
            }
            if clean_perf != "neutral":
                shot_entry["emotion"] = clean_perf
            plan_shots.append(shot_entry)

            line_provenance.append(
                {
                    "line_id": sp_line_id,
                    "speaker_id": ln.speaker_id,
                    "speaker_name": ln.speaker_name,
                    "character": character,
                    "role": ln.role,
                    "performance": clean_perf,
                    "is_cold_open": ln.is_cold_open,
                    "wav": wav_rel,
                }
            )

        for r_idx, character in enumerate(char_order):
            if is_splitscreen and cast[character].get("offscreen"):
                continue
            view, pos = DEFAULT_ACTOR_SLOTS[r_idx % len(DEFAULT_ACTOR_SLOTS)]
            actor_id = slugify_id(f"actor_{character.lower()}")
            actor_id_by_role[character.lower()] = actor_id
            actor_entry: dict[str, Any] = {
                "id": actor_id,
                "role": character,
                "view": view,
                "position": pos,
                "scale": 1.0,
            }
            scene_ch = scene_char_by_name.get(character.lower())
            if scene_ch and scene_ch.costume_override:
                actor_entry["costume"] = slugify_id(scene_ch.costume_override.lower())
            actors.append(actor_entry)

        bg_id = slugify_id((sc.background_id if (sc and sc.background_id) else sp_cfg.default_background).lower())
        bg_view = (sc.background_view if (sc and sc.background_view) else "establishing")

        if sc and sc.direction:
            direction_text = sc.direction.strip()
        else:
            direction_text = (
                f"Podclip export ({'with Cold-Open' if clip.cold_open else 'standard'}). "
                f"Source episode: {manifest.source.episode_id}"
            )

        block_obj: dict[str, Any] = {
            "id": "B01_main",
            "background": {
                "id": bg_id,
                "view": bg_view,
            },
            "direction": direction_text,
            "actors": actors,
            "lines": plan_lines,
            "shots": plan_shots,
        }

        # Populate block.props from SceneContext (strictly StoryPipe v3 compliant)
        if sc and sc.props_needed:
            block_props: list[dict[str, Any]] = []
            seen_prop_ids: set[str] = set()
            for pr in sc.props_needed:
                pid = slugify_id(pr.id.lower())
                if not pid or pid in seen_prop_ids:
                    continue
                seen_prop_ids.add(pid)
                prop_entry: dict[str, Any] = {"id": pid}
                holder_actor = actor_id_by_role.get((pr.holder or "").strip().lower())
                if pr.attach == "held" and holder_actor:
                    prop_entry["held_by"] = {"actor": holder_actor, "anchor": "right_hand"}
                elif pr.attach == "screen":
                    prop_entry["attach"] = "screen"
                elif holder_actor:
                    prop_entry["attach"] = holder_actor
                block_props.append(prop_entry)
            if block_props:
                block_obj["props"] = block_props

        # Populate block.actions from SceneContext visual_beats (strictly StoryPipe v3 compliant)
        if sc and sc.visual_beats:
            block_actions: list[dict[str, Any]] = []
            seen_act_ids: set[str] = set()
            for b_idx, vb in enumerate(sc.visual_beats, start=1):
                if not vb.description.strip():
                    continue
                aid = _action_id(vb.id, b_idx)
                if aid in seen_act_ids:
                    aid = f"B01.a{b_idx}"
                seen_act_ids.add(aid)
                kind = vb.kind if vb.kind in STORYPIPE_ACTION_KINDS else "other"
                block_actions.append(
                    {
                        "id": aid,
                        "text": vb.description.strip(),
                        "kind": kind,
                    }
                )
            if block_actions:
                block_obj["actions"] = block_actions

        plan_notes: list[str] = []
        if clip.reason:
            plan_notes.append(clip.reason)
        if sc:
            if sc.summary and sc.summary != clip.reason:
                plan_notes.append(f"Scene summary: {sc.summary}")
            if sc.background_prompt:
                bg_status = "existing library background" if sc.background_exists_in_library else "NEW background to generate"
                plan_notes.append(f"Background ({bg_id}, {bg_status}): {sc.background_prompt}")
            if sc.props_needed:
                prop_names = ", ".join(f"{p.id} ({p.name or p.id})" for p in sc.props_needed)
                plan_notes.append(f"Props needed: {prop_names}")
            plan_notes.append("Full scene builder handoff & missing-assets checklist: see scene_brief.json")

        episode_plan: dict[str, Any] = {
            "schema_version": "3.9" if is_splitscreen else "3.3",
            "kind": "storypipe.episode_plan",
            "mode": sp_mode,
            "episode_id": clip_slug,
            "title": clip.title,
            "language": lang_tag,
            "status": "draft",
            "notes": plan_notes,
            "cast": cast,
            **({"source_edit": _build_source_edit(clip, ordered_lines)} if is_splitscreen else {}),
            "blocks": [block_obj],
        }

        plan_path = clip_dir / "episode.plan.json"
        plan_path.write_text(
            json.dumps(episode_plan, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        artifacts.append(str(plan_path))

        scaffold_path: Path | None = None
        if is_splitscreen:
            scaffold_path = clip_dir / "splitscreen_project_scaffold.json"
            scaffold_path.write_text(
                json.dumps(_build_splitscreen_scaffold(cast, sp_cfg.sample_rate), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            artifacts.append(str(scaffold_path))

        # Write scene_brief.json for StoryPipe's scene builder
        scene_brief = _build_scene_brief(
            manifest=manifest,
            clip=clip,
            sc=sc,
            cast=cast,
            bg_id=bg_id,
            bg_view=bg_view,
            config=config,
        )
        brief_path = clip_dir / "scene_brief.json"
        brief_path.write_text(
            json.dumps(scene_brief, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        artifacts.append(str(brief_path))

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
                "capabilities": {
                    "performances": sorted(voice_performances[voice_id]),
                    "speed_control": False,
                    "emotion_control": False,
                },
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
            "storypipe_mode": sp_mode,
            "episode_id": manifest.source.episode_id,
            "campaign_id": manifest.campaign_id,
            "podcast_mode": manifest.metadata.get("podcast_mode", "roleplay"),
            "clip_id": clip.clip_id,
            "title": clip.title,
            "score": clip.score,
            "reason": clip.reason,
            "has_cold_open": clip.cold_open is not None,
            "has_scene_context": sc is not None,
            "series_repo": sp_cfg.series_repo,
            "background_id": bg_id,
            "cast_map": manifest.cast_map,
            "line_provenance": line_provenance,
            "episode_plan_path": str(plan_path),
            "scene_brief_path": str(brief_path),
            **({"splitscreen_scaffold_path": str(scaffold_path)} if scaffold_path else {}),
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
            "storypipe_mode": sp_mode,
            "clip_dir": str(clip_dir),
            "episode_plan_path": str(plan_path),
            "scene_brief_path": str(brief_path),
            **({"splitscreen_scaffold_path": str(scaffold_path)} if scaffold_path else {}),
            "voice_registry_paths": voice_files,
            "metadata_path": str(meta_path),
            "line_count": len(plan_lines),
            "artifacts": artifacts,
        }
