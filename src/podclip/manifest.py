"""Neutral intermediate format (clip_manifest.json) decoupling analysis from exporters.

Explicitly tracks BOTH:
- Real speaker: speaker_id, speaker_name (human voice in Voice-DB)
- Spoken character: character (active character in this campaign/episode/line, or same as speaker_name in talk mode)
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

MANIFEST_SCHEMA_VERSION = "1.0"

SourceKind = Literal["audio", "video", "rss", "youtube"]
ClipStatus = Literal["candidate", "approved", "rejected", "exported"]
VisualCueType = Literal["punch_zoom", "callout_card", "broll_query"]


@dataclass
class WordTiming:
    word: str
    start: float
    end: float


@dataclass
class ClipLine:
    line_id: str
    speaker_id: str
    role: str = ""
    text: str = ""
    start: float = 0.0
    end: float = 0.0
    words: list[WordTiming] = field(default_factory=list)
    is_cold_open: bool = False
    performance: str = "neutral"
    speaker_name: str = ""
    character: str | None = None

    def __post_init__(self) -> None:
        if not self.speaker_name:
            self.speaker_name = self.speaker_id
        # Keep role and character consistent & backward-compatible
        if self.role.upper() == "OOC":
            if self.character and self.character.upper() == "OOC":
                self.character = None
        else:
            if self.character is None and self.role:
                self.character = self.role
            elif not self.role:
                self.role = self.character or self.speaker_name

    @property
    def is_ooc(self) -> bool:
        return self.role.upper() == "OOC" or (self.character or "").upper() == "OOC"

    @property
    def effective_character(self) -> str:
        """Character label to display/bind (falls back to role, then speaker_name)."""
        return (self.character or self.role or self.speaker_name or self.speaker_id).strip()


@dataclass
class ClipSegment:
    start: float
    end: float
    kind: Literal["main", "cold_open"] = "main"


@dataclass
class ColdOpen:
    start: float
    end: float
    reason: str = ""
    lines: list[ClipLine] = field(default_factory=list)


@dataclass
class VisualCue:
    start: float
    end: float
    type: VisualCueType
    intensity: float | None = None
    text: str | None = None
    query: str | None = None



@dataclass
class SceneCharacter:
    name: str
    role: str = ""  # e.g. player_character | gm | npc | enemy | creature
    rig_hint: str = ""
    species: str = "human"
    state: str = ""  # physical/emotional state, e.g. "naked, shivering in snow"
    costume_override: str = ""  # optional wardrobe/outfit override slug or label
    staging: str = ""  # visual placement/action description


@dataclass
class SceneProp:
    id: str  # clean StoryPipe prop slug
    name: str = ""
    description: str = ""
    holder: str = ""  # character name or "scene"
    attach: str = "scene"  # held | scene | screen
    exists_in_library: bool = False


@dataclass
class VisualBeat:
    id: str
    description: str
    kind: str = "other"  # StoryPipe action kind enum
    line_id: str = ""
    actors: list[str] = field(default_factory=list)


@dataclass
class LinePerformance:
    performance: str = "neutral"
    delivery_style: str = "normal"  # normal | soft | whisper | loud | shout
    delivery_intensity: float = 0.7
    note: str = ""


@dataclass
class SceneContext:
    background_id: str = ""
    background_view: str = "establishing"
    background_exists_in_library: bool = False
    background_prompt: str = ""
    summary: str = ""
    direction: str = ""
    mood: str = ""
    characters_in_scene: list[SceneCharacter] = field(default_factory=list)
    props_needed: list[SceneProp] = field(default_factory=list)
    visual_beats: list[VisualBeat] = field(default_factory=list)
    line_performances: dict[str, LinePerformance] = field(default_factory=dict)
    gm_context_excerpt: str = ""
    source_window: list[float] | None = None

    def apply_to_clip_lines(self, clip: ClipCandidate) -> None:
        """Propagate extracted line_performances onto the clip's ClipLine objects."""
        if not self.line_performances:
            return
        all_lines = list(clip.lines) + (list(clip.cold_open.lines) if clip.cold_open else [])
        for ln in all_lines:
            lp = self.line_performances.get(ln.line_id)
            if lp and lp.performance:
                ln.performance = lp.performance


@dataclass
class ClipCandidate:
    clip_id: str
    title: str
    score: float
    reason: str
    status: ClipStatus = "candidate"
    cold_open: ColdOpen | None = None
    segments: list[ClipSegment] = field(default_factory=list)
    lines: list[ClipLine] = field(default_factory=list)
    visual_cues: list[VisualCue] = field(default_factory=list)
    scene_context: SceneContext | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def ordered_lines(self, exclude_ooc: bool = False) -> list[ClipLine]:
        """Return lines in playback order: cold-open lines first, then main lines."""
        ordered: list[ClipLine] = []
        if self.cold_open and self.cold_open.lines:
            for ln in self.cold_open.lines:
                if exclude_ooc and ln.is_ooc:
                    continue
                ordered.append(ln)
        for ln in self.lines:
            if exclude_ooc and ln.is_ooc:
                continue
            ordered.append(ln)
        return ordered


@dataclass
class UnknownSpeaker:
    temp_speaker_id: str
    sample_start: float
    sample_end: float
    sample_path: str | None = None
    sample_url: str | None = None
    resolved_name: str | None = None
    resolved_character: str | None = None
    resolved_role: str | None = None


@dataclass
class MediaSource:
    kind: SourceKind
    episode_id: str
    title: str
    media_url: str | None = None
    media_path: str | None = None
    duration: float = 0.0
    language: str = "de"
    feed_url: str | None = None
    guid: str | None = None
    published_at: str | None = None
    campaign_id: str | None = None


@dataclass
class ClipManifest:
    source: MediaSource
    clips: list[ClipCandidate] = field(default_factory=list)
    unknown_speakers: list[UnknownSpeaker] = field(default_factory=list)
    campaign_id: str | None = None
    cast_map: dict[str, dict[str, str]] = field(default_factory=dict)  # speaker_id -> {speaker_name, character}
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.campaign_id and not self.source.campaign_id:
            self.source.campaign_id = self.campaign_id
        elif self.source.campaign_id and not self.campaign_id:
            self.campaign_id = self.source.campaign_id

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClipManifest:
        src_d = dict(data["source"])
        source = MediaSource(**src_d)

        def _parse_line(ld: dict[str, Any]) -> ClipLine:
            words = [WordTiming(**w) for w in ld.get("words", [])]
            return ClipLine(
                line_id=ld["line_id"],
                speaker_id=ld["speaker_id"],
                speaker_name=ld.get("speaker_name") or ld["speaker_id"],
                character=ld.get("character"),
                role=ld.get("role", ""),
                text=ld["text"],
                start=float(ld["start"]),
                end=float(ld["end"]),
                words=words,
                is_cold_open=bool(ld.get("is_cold_open", False)),
                performance=ld.get("performance", "neutral"),
            )

        def _parse_visual_cue(vc: dict[str, Any]) -> VisualCue:
            return VisualCue(
                start=float(vc["start"]),
                end=float(vc["end"]),
                type=vc["type"],
                intensity=float(vc["intensity"]) if vc.get("intensity") is not None else None,
                text=vc.get("text"),
                query=vc.get("query"),
            )


        def _parse_scene_context(sc_raw: dict[str, Any] | None) -> SceneContext | None:
            if not sc_raw or not isinstance(sc_raw, dict):
                return None
            chars = [
                SceneCharacter(
                    name=str(ch.get("name", "")),
                    role=str(ch.get("role", "")),
                    rig_hint=str(ch.get("rig_hint", "")),
                    species=str(ch.get("species", "human")),
                    state=str(ch.get("state", "")),
                    costume_override=str(ch.get("costume_override", "")),
                    staging=str(ch.get("staging", "")),
                )
                for ch in (sc_raw.get("characters_in_scene") or [])
                if isinstance(ch, dict) and ch.get("name")
            ]
            props = [
                SceneProp(
                    id=str(pr.get("id", "")),
                    name=str(pr.get("name", "")),
                    description=str(pr.get("description", "")),
                    holder=str(pr.get("holder", "")),
                    attach=str(pr.get("attach", "scene")),
                    exists_in_library=bool(pr.get("exists_in_library", False)),
                )
                for pr in (sc_raw.get("props_needed") or [])
                if isinstance(pr, dict) and pr.get("id")
            ]
            beats = [
                VisualBeat(
                    id=str(vb.get("id", "")),
                    description=str(vb.get("description", "")),
                    kind=str(vb.get("kind", "other")),
                    line_id=str(vb.get("line_id", "")),
                    actors=[str(a) for a in (vb.get("actors") or [])],
                )
                for vb in (sc_raw.get("visual_beats") or [])
                if isinstance(vb, dict) and vb.get("description")
            ]
            line_perfs: dict[str, LinePerformance] = {}
            for lid, lpd in (sc_raw.get("line_performances") or {}).items():
                if isinstance(lpd, str):
                    line_perfs[str(lid)] = LinePerformance(performance=lpd)
                elif isinstance(lpd, dict):
                    line_perfs[str(lid)] = LinePerformance(
                        performance=str(lpd.get("performance", "neutral")),
                        delivery_style=str(lpd.get("delivery_style", "normal")),
                        delivery_intensity=float(lpd.get("delivery_intensity", 0.7)),
                        note=str(lpd.get("note", "")),
                    )
            sw_raw = sc_raw.get("source_window")
            sw = [float(sw_raw[0]), float(sw_raw[1])] if isinstance(sw_raw, (list, tuple)) and len(sw_raw) == 2 else None
            return SceneContext(
                background_id=str(sc_raw.get("background_id", "")),
                background_view=str(sc_raw.get("background_view", "establishing")),
                background_exists_in_library=bool(sc_raw.get("background_exists_in_library", False)),
                background_prompt=str(sc_raw.get("background_prompt", "")),
                summary=str(sc_raw.get("summary", "")),
                direction=str(sc_raw.get("direction", "")),
                mood=str(sc_raw.get("mood", "")),
                characters_in_scene=chars,
                props_needed=props,
                visual_beats=beats,
                line_performances=line_perfs,
                gm_context_excerpt=str(sc_raw.get("gm_context_excerpt", "")),
                source_window=sw,
            )

        clips: list[ClipCandidate] = []
        for cd in data.get("clips", []):
            co_raw = cd.get("cold_open")
            cold_open = None
            if co_raw:
                cold_open = ColdOpen(
                    start=float(co_raw["start"]),
                    end=float(co_raw["end"]),
                    reason=co_raw.get("reason", ""),
                    lines=[_parse_line(ln) for ln in co_raw.get("lines", [])],
                )
            segments = [ClipSegment(**s) for s in cd.get("segments", [])]
            lines = [_parse_line(ln) for ln in cd.get("lines", [])]
            visual_cues = [_parse_visual_cue(vc) for vc in cd.get("visual_cues", [])]
            clips.append(
                ClipCandidate(
                    clip_id=cd["clip_id"],
                    title=cd["title"],
                    score=float(cd["score"]),
                    reason=cd.get("reason", ""),
                    status=cd.get("status", "candidate"),
                    cold_open=cold_open,
                    segments=segments,
                    lines=lines,
                    visual_cues=visual_cues,
                    scene_context=_parse_scene_context(cd.get("scene_context")),
                    metadata=dict(cd.get("metadata", {})),
                )
            )

        unknowns = [UnknownSpeaker(**u) for u in data.get("unknown_speakers", [])]
        raw_cast = {
            str(k): {str(ik): str(iv) for ik, iv in v.items()}
            for k, v in (data.get("cast_map") or {}).items()
            if isinstance(v, dict)
        }
        return cls(
            source=source,
            clips=clips,
            unknown_speakers=unknowns,
            campaign_id=data.get("campaign_id") or source.campaign_id,
            cast_map=raw_cast,
            metadata=dict(data.get("metadata", {})),
            schema_version=data.get("schema_version", MANIFEST_SCHEMA_VERSION),
        )

    @classmethod
    def load(cls, path: str | Path) -> ClipManifest:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def approved_clips(self) -> list[ClipCandidate]:
        return [c for c in self.clips if c.status == "approved"]


def apply_character_overrides_to_clip(clip: ClipCandidate, raw_overrides: str) -> int:
    """Apply semicolon-separated overrides like 'max=Borum;clip_001_L002=NPC:Wirt' to clip lines."""
    if not raw_overrides or not raw_overrides.strip():
        return 0
    mapping: dict[str, str] = {}
    for pair in raw_overrides.split(";"):
        pair = pair.strip()
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        if k.strip() and v.strip():
            mapping[k.strip()] = v.strip()
    if not mapping:
        return 0

    changed = 0
    all_lines = list(clip.lines) + (list(clip.cold_open.lines) if clip.cold_open else [])
    for ln in all_lines:
        new_char = (
            mapping.get(ln.line_id)
            or mapping.get(ln.speaker_id)
            or mapping.get(ln.speaker_name)
        )
        if new_char:
            if new_char.upper() == "OOC":
                ln.role = "OOC"
                ln.character = None
            else:
                ln.character = new_char
                ln.role = new_char
            changed += 1
    return changed


def export_review_csv(manifest: ClipManifest, csv_path: str | Path) -> Path:
    """Export clip candidates to a local CSV file for manual review without Google Sheets."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "episode_id",
        "campaign_id",
        "clip_id",
        "status",
        "score",
        "title",
        "reason",
        "speaker_name",
        "character",
        "character_overrides",
        "has_cold_open",
        "visual_cue_count",
        "start",
        "end",
        "line_count",
        "preview_text",
    ]
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for clip in manifest.clips:
            lines = clip.ordered_lines()
            start = min((ln.start for ln in clip.lines), default=0.0)
            end = max((ln.end for ln in clip.lines), default=0.0)
            speakers = list(dict.fromkeys(ln.speaker_name for ln in lines if ln.speaker_name))
            characters = list(dict.fromkeys(ln.effective_character for ln in lines if ln.effective_character))
            preview = " / ".join(
                f"{ln.speaker_name} ({ln.effective_character}): {ln.text}" for ln in lines[:3]
            )[:240]
            writer.writerow(
                {
                    "episode_id": manifest.source.episode_id,
                    "campaign_id": manifest.campaign_id or "",
                    "clip_id": clip.clip_id,
                    "status": clip.status,
                    "score": f"{clip.score:.2f}",
                    "title": clip.title,
                    "reason": clip.reason,
                    "speaker_name": ", ".join(speakers),
                    "character": ", ".join(characters),
                    "character_overrides": "",
                    "has_cold_open": "yes" if clip.cold_open else "no",
                    "visual_cue_count": len(clip.visual_cues),
                    "start": f"{start:.2f}",
                    "end": f"{end:.2f}",
                    "line_count": len(lines),
                    "preview_text": preview,
                }
            )
    return out


def apply_review_csv(manifest: ClipManifest, csv_path: str | Path) -> int:
    """Apply status decisions (Go/approved/rejected) and optional character_overrides from a local CSV."""
    status_by_id: dict[str, ClipStatus] = {}
    overrides_by_id: dict[str, str] = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = (row.get("clip_id") or "").strip()
            if not cid:
                continue
            raw_status = (row.get("status") or "").strip().lower()
            if raw_status in {"go", "approved", "yes", "ok", "1"}:
                status_by_id[cid] = "approved"
            elif raw_status in {"reject", "rejected", "no", "skip", "0"}:
                status_by_id[cid] = "rejected"
            elif raw_status == "exported":
                status_by_id[cid] = "exported"
            elif raw_status == "candidate":
                status_by_id[cid] = "candidate"
            if (row.get("character_overrides") or "").strip():
                overrides_by_id[cid] = row["character_overrides"].strip()

    updated = 0
    for clip in manifest.clips:
        clip_changed = False
        if clip.clip_id in status_by_id and clip.status != status_by_id[clip.clip_id]:
            clip.status = status_by_id[clip.clip_id]
            clip_changed = True
        if clip.clip_id in overrides_by_id:
            if apply_character_overrides_to_clip(clip, overrides_by_id[clip.clip_id]) > 0:
                clip_changed = True
        if clip_changed:
            updated += 1
    return updated
