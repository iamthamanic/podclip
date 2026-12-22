"""Neutral intermediate format (clip_manifest.json) decoupling analysis from exporters."""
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
    role: str
    text: str
    start: float
    end: float
    words: list[WordTiming] = field(default_factory=list)
    is_cold_open: bool = False
    performance: str = "neutral"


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
    metadata: dict[str, Any] = field(default_factory=dict)

    def ordered_lines(self, exclude_ooc: bool = False) -> list[ClipLine]:
        """Return lines in playback order: cold-open lines first, then main lines."""
        ordered: list[ClipLine] = []
        if self.cold_open and self.cold_open.lines:
            for ln in self.cold_open.lines:
                if exclude_ooc and ln.role.upper() == "OOC":
                    continue
                ordered.append(ln)
        for ln in self.lines:
            if exclude_ooc and ln.role.upper() == "OOC":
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


@dataclass
class ClipManifest:
    source: MediaSource
    clips: list[ClipCandidate] = field(default_factory=list)
    unknown_speakers: list[UnknownSpeaker] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = MANIFEST_SCHEMA_VERSION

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
        src_d = data["source"]
        source = MediaSource(**src_d)

        def _parse_line(ld: dict[str, Any]) -> ClipLine:
            words = [WordTiming(**w) for w in ld.get("words", [])]
            return ClipLine(
                line_id=ld["line_id"],
                speaker_id=ld["speaker_id"],
                role=ld["role"],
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
                    metadata=dict(cd.get("metadata", {})),
                )
            )

        unknowns = [UnknownSpeaker(**u) for u in data.get("unknown_speakers", [])]
        return cls(
            source=source,
            clips=clips,
            unknown_speakers=unknowns,
            metadata=dict(data.get("metadata", {})),
            schema_version=data.get("schema_version", MANIFEST_SCHEMA_VERSION),
        )

    @classmethod
    def load(cls, path: str | Path) -> ClipManifest:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def approved_clips(self) -> list[ClipCandidate]:
        return [c for c in self.clips if c.status == "approved"]


def export_review_csv(manifest: ClipManifest, csv_path: str | Path) -> Path:
    """Export clip candidates to a local CSV file for manual review without Google Sheets."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "episode_id",
        "clip_id",
        "status",
        "score",
        "title",
        "reason",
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
            preview = " / ".join(f"{ln.role}: {ln.text}" for ln in lines[:3])[:240]
            writer.writerow(
                {
                    "episode_id": manifest.source.episode_id,
                    "clip_id": clip.clip_id,
                    "status": clip.status,
                    "score": f"{clip.score:.2f}",
                    "title": clip.title,
                    "reason": clip.reason,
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
    """Apply status decisions (Go/approved/rejected) from a local review CSV back onto the manifest."""
    status_by_id: dict[str, ClipStatus] = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = (row.get("clip_id") or "").strip()
            raw_status = (row.get("status") or "").strip().lower()
            if not cid:
                continue
            if raw_status in {"go", "approved", "yes", "ok", "1"}:
                status_by_id[cid] = "approved"
            elif raw_status in {"reject", "rejected", "no", "skip", "0"}:
                status_by_id[cid] = "rejected"
            elif raw_status == "exported":
                status_by_id[cid] = "exported"
            elif raw_status == "candidate":
                status_by_id[cid] = "candidate"

    updated = 0
    for clip in manifest.clips:
        if clip.clip_id in status_by_id and clip.status != status_by_id[clip.clip_id]:
            clip.status = status_by_id[clip.clip_id]
            updated += 1
    return updated
