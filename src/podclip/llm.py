"""Swappable LLM provider for Stage 2 character/role tagging, viral clip scoring, Cold-Open hooks, and visual_cues.

Supports:
- Ollama Cloud (default: glm-5.3-flash via OpenAI-compatible /chat/completions)
- Google Gemini (e.g. gemini-2.5-flash via OpenAI-compatible endpoint or native generateContent)
- Any OpenAI-compatible API via LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from .config import LLMConfig
from .manifest import (
    ClipCandidate,
    ClipLine,
    ClipSegment,
    ColdOpen,
    VisualCue,
)
from .prefilter import EnergyWindow
from .transcribe import TranscriptSegment

VALID_VISUAL_CUE_TYPES = {"punch_zoom", "callout_card", "broll_query"}


@dataclass
class TranscriptChunk:
    chunk_index: int
    segments: list[TranscriptSegment]


def chunk_transcript(
    segments: list[TranscriptSegment],
    *,
    max_chars: int = 18000,
    overlap_segments: int = 6,
) -> list[TranscriptChunk]:
    """Split a long (1-2h) episode transcript into overlapping chunks for LLM analysis."""
    if not segments:
        return []

    chunks: list[TranscriptChunk] = []
    start_idx = 0
    chunk_idx = 0

    while start_idx < len(segments):
        cur: list[TranscriptSegment] = []
        char_count = 0
        idx = start_idx
        while idx < len(segments):
            seg = segments[idx]
            line_len = len(seg.text) + 48
            if cur and char_count + line_len > max_chars:
                break
            cur.append(seg)
            char_count += line_len
            idx += 1

        chunks.append(TranscriptChunk(chunk_index=chunk_idx, segments=cur))
        chunk_idx += 1
        if idx >= len(segments):
            break
        start_idx = max(start_idx + 1, idx - overlap_segments)

    return chunks


def extract_json_payload(text: str) -> Any:
    """Robustly extract JSON from an LLM response (handles markdown code fences)."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


def parse_visual_cues(raw_cues: Any) -> list[VisualCue]:
    """Validate and parse optional visual_cues emitted by the LLM."""
    if not isinstance(raw_cues, list):
        return []
    out: list[VisualCue] = []
    for item in raw_cues:
        if not isinstance(item, dict):
            continue
        cue_type = str(item.get("type", "")).strip()
        if cue_type not in VALID_VISUAL_CUE_TYPES:
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end < start:
            start, end = end, start
        intensity = None
        if item.get("intensity") is not None:
            try:
                intensity = float(item["intensity"])
            except (TypeError, ValueError):
                intensity = None
        text = str(item["text"]).strip() if item.get("text") else None
        query = str(item["query"]).strip() if item.get("query") else None
        out.append(
            VisualCue(
                start=round(start, 3),
                end=round(end, 3),
                type=cue_type,  # type: ignore[arg-type]
                intensity=intensity,
                text=text,
                query=query,
            )
        )
    return out


class LLMClient:
    """Swappable LLM client supporting OpenAI-compatible (Ollama Cloud, Gemini OpenAI) & native Gemini."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        transport: Callable[[str, str], str] | None = None,
    ) -> None:
        self.config = config
        self._transport = transport

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if self._transport is not None:
            return self._transport(system_prompt, user_prompt)

        base = self.config.base_url.rstrip("/")
        if "generativelanguage.googleapis.com" in base and "/openai" not in base:
            return self._complete_gemini_native(base, system_prompt, user_prompt)
        return self._complete_openai_compat(base, system_prompt, user_prompt)

    def _complete_openai_compat(self, base: str, system_prompt: str, user_prompt: str) -> str:
        url = f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 400 and "reasoning_effort" in payload:
                payload.pop("reasoning_effort", None)
                resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"]

    def _complete_gemini_native(self, base: str, system_prompt: str, user_prompt: str) -> str:
        url = f"{base}/models/{self.config.model}:generateContent"
        params = {"key": self.config.api_key} if self.config.api_key else {}
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            resp = client.post(url, params=params, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def tag_roles(
        self,
        segments: list[TranscriptSegment],
        *,
        known_roles: list[str],
        speaker_hints: dict[str, Any] | None = None,
        campaign_id: str | None = None,
    ) -> dict[str, str]:
        """Stage 2 (roleplay mode): Tag each segment with its active spoken character (or NPC:<Name>, Erzähler, OOC).

        Receives real speaker names + active campaign/episode character hints from Stage 1 Voice-DB,
        while allowing mid-episode character switches and NPC voices.
        """
        system_prompt = (
            "Du bist ein präziser Charakter- und Rollen-Tagger für deutsche Tabletop-RPG / DnD-Podcasts "
            "(z. B. Verprügelt mit Drachen). Trenne strikt zwischen dem echten Sprecher (Mensch) und dem "
            "gesprochenen Charakter (Figur). Ein Sprecher kann im Verlauf einer Folge auch kurzzeitig den "
            "Charakter wechseln, einen NPC sprechen ('NPC:<Name>'), als 'Erzähler' sprechen oder 'OOC' "
            "(Würfel-/Regel-/Off-Topic-Talk) sein. Antworte ausschließlich mit validem JSON."
        )
        role_map: dict[str, str] = {}
        chunks = chunk_transcript(
            segments,
            max_chars=self.config.chunk_max_chars,
            overlap_segments=self.config.chunk_overlap_segments,
        )

        for ch in chunks:
            lines_text = "\n".join(
                f"{s.segment_id} [{s.start:.2f}-{s.end:.2f}] ({self._format_speaker_label(s.speaker_id, speaker_hints)}): {s.text}"
                for s in ch.segments
            )
            camp_line = f"Aktive Kampagne: {campaign_id}\n" if campaign_id else ""
            user_prompt = (
                f"{camp_line}"
                f"Bekannte Hauptcharaktere/Rollen: {', '.join(known_roles)}.\n"
                f"Echte Sprecher & Standard-Charakter-Hinweise (Voice-DB/Cast): {json.dumps(speaker_hints or {}, ensure_ascii=False)}.\n"
                "Tagge jede segment_id mit dem tatsächlich gesprochenen Charakter in dieser Zeile "
                "(z. B. 'Faruk', 'Borum', 'Gumo', 'Erzähler', 'NPC:<Name>' für Nebenfiguren, oder 'OOC').\n"
                'Gib JSON zurück im Format: {"roles": {"seg_0001": "Erzähler", ...}}\n\n'
                f"Transkript:\n{lines_text}"
            )
            raw = self.complete(system_prompt, user_prompt)
            parsed = extract_json_payload(raw)

            # Accept {"roles": {...}}, {"characters": {...}}, or {"lines": {sid: {"character": ...}}}
            raw_map = parsed.get("roles") or parsed.get("characters") or parsed.get("lines") or {}
            for sid, val in raw_map.items():
                if isinstance(val, dict):
                    chosen = val.get("character") or val.get("role") or ""
                else:
                    chosen = str(val)
                if str(chosen).strip():
                    role_map[str(sid)] = str(chosen).strip()
        return role_map

    @staticmethod
    def _format_speaker_label(raw_spk_id: str, speaker_hints: dict[str, Any] | None) -> str:
        if not speaker_hints or raw_spk_id not in speaker_hints:
            return raw_spk_id
        hint = speaker_hints[raw_spk_id]
        if isinstance(hint, dict):
            sname = hint.get("speaker_name") or raw_spk_id
            ch = hint.get("character") or ""
            return f"{sname} -> {ch}" if ch and ch != sname else sname
        return f"{raw_spk_id}: {hint}"

    def score_clips(
        self,
        segments: list[TranscriptSegment],
        roles: dict[str, str],
        *,
        episode_title: str,
        energy_windows: list[EnergyWindow] | None = None,
        speaker_info: dict[str, dict[str, str]] | None = None,
        podcast_mode: str = "roleplay",
    ) -> list[ClipCandidate]:
        """Score viral clip candidates, suggest Cold-Open hooks, and emit optional visual_cues."""
        system_prompt = (
            "Du bist ein erfahrener Short-Form-Video-Producer für virale Podcast-Clips (Reels/TikTok/Shorts). "
            "Finde die lustigsten, pointiertesten 20-60s Dialog-Clips. "
            "Wenn ein lustiger Dialog langsam startet, schlage im Cold-Open-Modus einen 2-4s Punch-Hook "
            "aus einer anderen Stelle der Folge zum Davorschneiden vor. "
            "Zusätzlich kannst du pro Clip optionale visual_cues ausgeben: "
            "punch_zoom (für Pointen/Betonungen, intensity 0.10-0.15), "
            "callout_card (für Zahlen/Keywords, Feld text), "
            "broll_query (für bildhafte Konzepte, Feld query). "
            "Antworte ausschließlich mit validem JSON."
        )

        seg_by_id = {s.segment_id: s for s in segments}
        all_candidates: list[ClipCandidate] = []
        seen_keys: set[tuple[str, ...]] = set()
        info_map = speaker_info or {}

        chunks = chunk_transcript(
            segments,
            max_chars=self.config.chunk_max_chars,
            overlap_segments=self.config.chunk_overlap_segments,
        )

        energy_hint = [
            {"start": w.start, "end": w.end, "score": w.score}
            for w in (energy_windows or [])[:15]
        ]


        def _expand_continuous_span(selected_ids: list[str]) -> list[TranscriptSegment]:
            """Return all transcript segments spanning [min_start, max_end] of selected_ids chronologically."""
            chosen = [seg_by_id[sid] for sid in selected_ids if sid in seg_by_id]
            if not chosen:
                return []
            span_start = min(s.start for s in chosen)
            span_end = max(s.end for s in chosen)
            selected_set = set(selected_ids)
            expanded = [
                s
                for s in segments
                if s.segment_id in selected_set
                or (s.end > span_start + 0.05 and s.start < span_end - 0.05)
            ]
            expanded.sort(key=lambda s: (s.start, s.end))
            return expanded

        def _build_line(line_id: str, seg: TranscriptSegment, is_cold_open: bool) -> ClipLine:
            s_meta = info_map.get(seg.speaker_id) or {}
            canon_spk_id = s_meta.get("speaker_id") or seg.speaker_id
            real_name = s_meta.get("speaker_name") or canon_spk_id
            default_char = s_meta.get("character") or real_name

            if podcast_mode == "talk":
                # In talk podcasts, character is always the real speaker name; no RPG/OOC tagging.
                return ClipLine(
                    line_id=line_id,
                    speaker_id=canon_spk_id,
                    speaker_name=real_name,
                    character=real_name,
                    role=real_name,
                    text=seg.text,
                    start=seg.start,
                    end=seg.end,
                    words=list(seg.words),
                    is_cold_open=is_cold_open,
                )

            tagged = (roles.get(seg.segment_id) or default_char).strip()
            if tagged.upper() == "OOC":
                return ClipLine(
                    line_id=line_id,
                    speaker_id=canon_spk_id,
                    speaker_name=real_name,
                    character=None,
                    role="OOC",
                    text=seg.text,
                    start=seg.start,
                    end=seg.end,
                    words=list(seg.words),
                    is_cold_open=is_cold_open,
                )
            return ClipLine(
                line_id=line_id,
                speaker_id=canon_spk_id,
                speaker_name=real_name,
                character=tagged,
                role=tagged,
                text=seg.text,
                start=seg.start,
                end=seg.end,
                words=list(seg.words),
                is_cold_open=is_cold_open,
            )

        for ch in chunks:
            transcript_block = "\n".join(
                f"{s.segment_id} [{s.start:.2f}-{s.end:.2f}] "
                f"{(info_map.get(s.speaker_id) or {}).get('speaker_name', s.speaker_id)}"
                f" ({roles.get(s.segment_id, (info_map.get(s.speaker_id) or {}).get('character', s.speaker_id))}): {s.text}"
                for s in ch.segments
            )
            user_prompt = (
                f"Episode: {episode_title}\n"
                f"Podcast-Modus: {podcast_mode}\n"
                f"Audio-Energie-/Lach-Peaks (Hinweise): {json.dumps(energy_hint, ensure_ascii=False)}\n\n"
                "Gib JSON zurück im Format:\n"
                "{\n"
                '  "clips": [\n'
                "    {\n"
                '      "title": "Kurzer viraler Titel",\n'
                '      "score": 9.2,\n'
                '      "reason": "Warum der Clip funktioniert",\n'
                '      "segment_ids": ["seg_0003", "seg_0004"],\n'
                '      "cold_open": {\n'
                '        "segment_ids": ["seg_0006"],\n'
                '        "reason": "Starker 2-4s Hook vor dem langsamen Aufbau"\n'
                "      },\n"
                '      "visual_cues": [\n'
                '        {"start": 9.5, "end": 11.2, "type": "callout_card", "text": "12 Goldmünzen"},\n'
                '        {"start": 15.2, "end": 16.5, "type": "punch_zoom", "intensity": 0.12},\n'
                '        {"start": 6.0, "end": 8.0, "type": "broll_query", "query": "medieval tavern door kick"}\n'
                "      ],\n"
                '      "tags": ["dnd", "vmd", "rpg"],\n'
                '      "caption_copy": "Kurze Social-Caption"\n'
                "    }\n"
                "  ]\n"
                "}\n\n"
                f"Transkript:\n{transcript_block}"
            )

            raw = self.complete(system_prompt, user_prompt)
            parsed = extract_json_payload(raw)

            for raw_clip in parsed.get("clips") or []:
                seg_ids = [str(sid) for sid in (raw_clip.get("segment_ids") or []) if str(sid) in seg_by_id]
                if not seg_ids:
                    continue
                dedup_key = tuple(seg_ids)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                clip_idx = len(all_candidates) + 1
                clip_id = f"clip_{clip_idx:03d}"

                main_segs = _expand_continuous_span(seg_ids)
                main_lines = [
                    _build_line(f"{clip_id}_L{li:03d}", seg, is_cold_open=False)
                    for li, seg in enumerate(main_segs, start=1)
                ]

                cold_open_obj: ColdOpen | None = None
                segments_list: list[ClipSegment] = []
                co_raw = raw_clip.get("cold_open")
                if isinstance(co_raw, dict) and co_raw.get("segment_ids"):
                    co_ids = [str(sid) for sid in co_raw["segment_ids"] if str(sid) in seg_by_id]
                    if co_ids:
                        co_segs = _expand_continuous_span(co_ids)
                        co_lines = [
                            _build_line(f"{clip_id}_CO{ci:02d}", seg, is_cold_open=True)
                            for ci, seg in enumerate(co_segs, start=1)
                        ]
                        co_start = min(ln.start for ln in co_lines)
                        co_end = max(ln.end for ln in co_lines)
                        cold_open_obj = ColdOpen(
                            start=co_start,
                            end=co_end,
                            reason=str(co_raw.get("reason", "")),
                            lines=co_lines,
                        )
                        segments_list.append(ClipSegment(start=co_start, end=co_end, kind="cold_open"))

                main_start = min(ln.start for ln in main_lines)
                main_end = max(ln.end for ln in main_lines)
                segments_list.append(ClipSegment(start=main_start, end=main_end, kind="main"))

                visual_cues = parse_visual_cues(raw_clip.get("visual_cues"))

                all_candidates.append(
                    ClipCandidate(
                        clip_id=clip_id,
                        title=str(raw_clip.get("title") or f"Clip {clip_idx}"),
                        score=float(raw_clip.get("score") or 0.0),
                        reason=str(raw_clip.get("reason") or ""),
                        status="candidate",
                        cold_open=cold_open_obj,
                        segments=segments_list,
                        lines=main_lines,
                        visual_cues=visual_cues,
                        metadata={
                            "tags": list(raw_clip.get("tags") or []),
                            "caption_copy": str(raw_clip.get("caption_copy") or ""),
                        },
                    )
                )

        all_candidates.sort(key=lambda c: c.score, reverse=True)
        return all_candidates
