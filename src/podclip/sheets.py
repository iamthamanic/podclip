"""Optional Google Sheets sync for review/approval UI.

Exposes campaign_id, real speaker_name, spoken character, and character_overrides columns.
Requires GOOGLE_SHEET_ID and GOOGLE_SERVICE_ACCOUNT_JSON (file path or inline JSON string).
If not configured, Podclip works completely offline via clip_manifest.json and local CSV review.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import SheetsConfig
from .manifest import ClipManifest, ClipStatus, apply_character_overrides_to_clip


def _load_service_account_dict(raw_value: str) -> dict[str, Any]:
    val = raw_value.strip()
    if val.startswith("{"):
        return json.loads(val)
    return json.loads(Path(val).read_text(encoding="utf-8"))


def _open_spreadsheet(cfg: SheetsConfig):
    if not cfg.sheet_id or not cfg.service_account_json:
        raise RuntimeError(
            "Google Sheets is not configured. Set GOOGLE_SHEET_ID and GOOGLE_SERVICE_ACCOUNT_JSON, "
            "or use local CSV review (podclip sheet export-csv / import-csv)."
        )
    try:
        import gspread
        from google.oauth2.service_account import Credentials
    except ImportError as exc:
        raise RuntimeError(
            "Google Sheets dependencies not installed. Run: pip install 'podclip[sheets]'"
        ) from exc

    info = _load_service_account_dict(cfg.service_account_json)
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds = Credentials.from_service_account_info(info, scopes=scopes)
    gc = gspread.authorize(creds)
    return gc.open_by_key(cfg.sheet_id)


def _get_or_create_worksheet(spreadsheet, title: str, headers: list[str]):
    try:
        ws = spreadsheet.worksheet(title)
    except Exception:
        ws = spreadsheet.add_worksheet(title=title, rows=200, cols=len(headers))
        ws.append_row(headers)
    return ws


def push_manifest_to_sheet(manifest: ClipManifest, cfg: SheetsConfig) -> dict[str, int]:
    """Push clip candidates and unknown speakers to the configured Google Sheet."""
    ss = _open_spreadsheet(cfg)

    clip_headers = [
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
        "visual_cues",
        "start",
        "end",
        "preview_text",
    ]
    ws_clips = _get_or_create_worksheet(ss, cfg.clips_worksheet, clip_headers)
    existing_keys = {
        (str(r.get("episode_id", "")), str(r.get("clip_id", "")))
        for r in ws_clips.get_all_records()
    }

    pushed_clips = 0
    for clip in manifest.clips:
        key = (manifest.source.episode_id, clip.clip_id)
        if key in existing_keys:
            continue
        lines = clip.ordered_lines()
        start = min((ln.start for ln in clip.lines), default=0.0)
        end = max((ln.end for ln in clip.lines), default=0.0)
        speakers = ", ".join(dict.fromkeys(ln.speaker_name for ln in lines if ln.speaker_name))
        characters = ", ".join(dict.fromkeys(ln.effective_character for ln in lines if ln.effective_character))
        preview = " / ".join(
            f"{ln.speaker_name} ({ln.effective_character}): {ln.text}" for ln in lines[:3]
        )[:240]
        ws_clips.append_row(
            [
                manifest.source.episode_id,
                manifest.campaign_id or "",
                clip.clip_id,
                clip.status,
                round(clip.score, 2),
                clip.title,
                clip.reason,
                speakers,
                characters,
                "",
                "yes" if clip.cold_open else "no",
                len(clip.visual_cues),
                round(start, 2),
                round(end, 2),
                preview,
            ]
        )
        pushed_clips += 1

    spk_headers = [
        "episode_id",
        "campaign_id",
        "temp_speaker_id",
        "sample_start",
        "sample_end",
        "sample_url_or_path",
        "resolved_speaker_name",
        "resolved_character",
    ]
    ws_spk = _get_or_create_worksheet(ss, cfg.speakers_worksheet, spk_headers)
    existing_spk = {
        (str(r.get("episode_id", "")), str(r.get("temp_speaker_id", "")))
        for r in ws_spk.get_all_records()
    }

    pushed_speakers = 0
    for unk in manifest.unknown_speakers:
        key = (manifest.source.episode_id, unk.temp_speaker_id)
        if key in existing_spk:
            continue
        ws_spk.append_row(
            [
                manifest.source.episode_id,
                manifest.campaign_id or "",
                unk.temp_speaker_id,
                unk.sample_start,
                unk.sample_end,
                unk.sample_url or unk.sample_path or "",
                unk.resolved_name or "",
                unk.resolved_character or unk.resolved_role or "",
            ]
        )
        pushed_speakers += 1

    return {"pushed_clips": pushed_clips, "pushed_speakers": pushed_speakers}


def pull_approvals_from_sheet(manifest: ClipManifest, cfg: SheetsConfig) -> int:
    """Pull rows marked 'Go'/'approved'/'rejected' and optional character_overrides from Google Sheets."""
    ss = _open_spreadsheet(cfg)
    ws_clips = ss.worksheet(cfg.clips_worksheet)
    rows = ws_clips.get_all_records()

    decisions: dict[str, ClipStatus] = {}
    overrides: dict[str, str] = {}
    for row in rows:
        if str(row.get("episode_id", "")).strip() != manifest.source.episode_id:
            continue
        cid = str(row.get("clip_id", "")).strip()
        raw = str(row.get("status", "")).strip().lower()
        if raw in {"go", "approved", "yes", "ok"}:
            decisions[cid] = "approved"
        elif raw in {"reject", "rejected", "no", "skip"}:
            decisions[cid] = "rejected"
        ov = str(row.get("character_overrides", "")).strip()
        if ov:
            overrides[cid] = ov

    updated = 0
    for clip in manifest.clips:
        changed = False
        if clip.clip_id in decisions and clip.status != decisions[clip.clip_id]:
            clip.status = decisions[clip.clip_id]
            changed = True
        if clip.clip_id in overrides:
            if apply_character_overrides_to_clip(clip, overrides[clip.clip_id]) > 0:
                changed = True
        if changed:
            updated += 1
    return updated
