"""Swappable LLM provider for Stage 2 character/role tagging, viral clip scoring, Cold-Open hooks, and visual_cues.

Supports:
- Ollama Cloud (default: glm-5.3-flash via OpenAI-compatible /chat/completions)
- Google Gemini (e.g. gemini-2.5-flash via OpenAI-compatible endpoint or native generateContent)
- Any OpenAI-compatible API via LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from .agent_handoff import (
    AgentTasksPendingError,
    AgentTaskStore,
    extract_json_payload,
)
from .config import DEFAULT_STORYPIPE_PERFORMANCES, LLMConfig
from .ingest import slugify_id
from .manifest import (
    ClipCandidate,
    ClipLine,
    ClipSegment,
    ColdOpen,
    LinePerformance,
    SceneCharacter,
    SceneContext,
    SceneProp,
    VisualBeat,
    VisualCue,
)
from .prefilter import EnergyWindow
from .transcribe import TranscriptSegment

VALID_VISUAL_CUE_TYPES = {"punch_zoom", "callout_card", "broll_query"}
STORYPIPE_ACTION_KINDS = {
    "camera",
    "effect",
    "expression",
    "gesture",
    "look",
    "movement",
    "other",
    "pose",
    "prop",
    "sound",
    "static",
}
STORYPIPE_DELIVERY_STYLES = {"normal", "soft", "whisper", "loud", "shout"}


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


def build_cli_command(
    cli_command: str,
    *,
    model: str = "",
    prompt_file: str | None = None,
) -> tuple[list[str], bool]:
    """Build a safe subprocess argv list from a CLI command template (no shell=True).

    Supports:
    - Shorthand "gemini" -> ["gemini", "-m", model] (or ["gemini"] if model is empty)
    - Placeholders {model} and {prompt_file} in command tokens.
    Returns (argv, uses_prompt_file).
    """
    raw = (cli_command or "").strip()
    if not raw:
        raise ValueError(
            "LLM cli mode requires a command via --llm-cli-cmd, PODCLIP_LLM_CLI_CMD, "
            "or llm.cli_command (e.g. 'gemini -m {model}')."
        )
    if raw == "gemini":
        argv = ["gemini", "-m", model] if model else ["gemini"]
        return argv, False

    tokens = shlex.split(raw)
    uses_prompt_file = any("{prompt_file}" in tok for tok in tokens)
    if uses_prompt_file and prompt_file is None:
        raise ValueError("prompt_file path must be provided when {prompt_file} placeholder is used.")

    argv: list[str] = []
    for tok in tokens:
        replaced = tok.replace("{model}", model)
        if prompt_file is not None:
            replaced = replaced.replace("{prompt_file}", prompt_file)
        argv.append(replaced)
    return argv, uses_prompt_file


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




def build_fallback_scene_context(
    clip: ClipCandidate,
    *,
    default_background: str = "tavern_main",
    source_window: list[float] | None = None,
) -> SceneContext:
    """Create a deterministic minimal SceneContext when LLM extraction is disabled or unavailable."""
    chars: list[SceneCharacter] = []
    seen: set[str] = set()
    line_perfs: dict[str, LinePerformance] = {}
    for ln in clip.ordered_lines():
        ch = ln.effective_character
        if ch and ch.upper() != "OOC" and ch not in seen:
            seen.add(ch)
            chars.append(SceneCharacter(name=ch, role="gm" if ch.lower() in {"erzähler", "gm", "dm", "narrator"} else "player_character"))
        line_perfs[ln.line_id] = LinePerformance(performance=ln.performance or "neutral")
    return SceneContext(
        background_id=slugify_id(default_background or "scene_main"),
        background_view="establishing",
        background_exists_in_library=False,
        background_prompt="",
        summary=clip.reason or clip.title,
        direction=clip.reason or clip.title,
        mood="",
        characters_in_scene=chars,
        props_needed=[],
        visual_beats=[],
        line_performances=line_perfs,
        gm_context_excerpt="",
        source_window=source_window,
    )



def _format_character_profiles(character_profiles: dict[str, Any] | None) -> str:
    """Format series-repo character profiles (species, rig, appearance, traits, outfits) for LLM prompts."""
    if not character_profiles:
        return ""
    lines: list[str] = []
    for name, info in character_profiles.items():
        if isinstance(info, str):
            lines.append(f"- {name}: {info}")
            continue
        if not isinstance(info, dict):
            continue
        parts: list[str] = []
        if info.get("species"):
            parts.append(f"species={info['species']}")
        if info.get("rig"):
            parts.append(f"rig={info['rig']}")
        if info.get("appearance"):
            parts.append(f"appearance={info['appearance']}")
        elif info.get("description"):
            parts.append(f"description={info['description']}")
        if info.get("traits"):
            parts.append(f"traits={info['traits']}")
        outfits = info.get("outfits") or []
        if outfits:
            parts.append(f"outfits={', '.join(str(o) for o in outfits[:8])}")
        aliases = info.get("aliases") or []
        if aliases:
            parts.append(f"aliases={', '.join(str(a) for a in aliases[:5])}")
        lines.append(f"- {name}: " + ("; ".join(parts) if parts else "(registered character)"))
    return "\n".join(lines)


def _lookup_character_profile(
    name: str,
    character_profiles: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not character_profiles or not name:
        return None
    key = name.strip().lower()
    for pname, info in character_profiles.items():
        if not isinstance(info, dict):
            continue
        if pname.strip().lower() == key:
            return info
        cid = str(info.get("character_id") or "").strip().lower()
        if cid and cid == key:
            return info
        for alias in info.get("aliases") or []:
            if str(alias).strip().lower() == key:
                return info
    return None


def parse_scene_context_response(
    parsed: dict[str, Any],
    clip: ClipCandidate,
    *,
    known_backgrounds: list[str] | None = None,
    known_props: list[str] | None = None,
    allowed_performances: list[str] | None = None,
    character_profiles: dict[str, Any] | None = None,
    default_background: str = "tavern_main",
    source_window: list[float] | None = None,
) -> SceneContext:
    """Validate and normalize an LLM JSON payload into a clean SceneContext."""
    known_bg_set = {slugify_id(b.lower()) for b in (known_backgrounds or []) if b}
    known_prop_set = {slugify_id(p.lower()) for p in (known_props or []) if p}
    perf_list = list(allowed_performances or DEFAULT_STORYPIPE_PERFORMANCES)
    perf_set = {p.strip().lower() for p in perf_list if p}
    if "neutral" not in perf_set:
        perf_set.add("neutral")

    raw_bg_id = str(parsed.get("background_id") or parsed.get("location_slug") or default_background).strip()
    bg_id = slugify_id((raw_bg_id or default_background).lower())
    bg_view = str(parsed.get("background_view") or "establishing").strip() or "establishing"
    bg_exists = bg_id in known_bg_set if known_bg_set else bool(parsed.get("background_exists_in_library", False))

    characters: list[SceneCharacter] = []
    seen_chars: set[str] = set()
    for ch in parsed.get("characters_in_scene") or []:
        if not isinstance(ch, dict):
            continue
        name = str(ch.get("name") or "").strip()
        if not name or name.lower() in seen_chars:
            continue
        seen_chars.add(name.lower())
        prof = _lookup_character_profile(name, character_profiles)
        canon_species = (str(prof.get("species") or "").strip() if prof else "")
        canon_rig = (str(prof.get("rig") or "").strip() if prof else "")
        raw_rig_hint = str(ch.get("rig_hint") or "").strip()
        resolved_rig = slugify_id(canon_rig or raw_rig_hint) if (canon_rig or raw_rig_hint) else ""
        resolved_species = canon_species or (str(ch.get("species") or "human").strip() or "human")
        raw_role = str(ch.get("role") or "").strip()
        if prof is not None and raw_role.lower() in {"", "npc"}:
            prof_role = str(prof.get("role") or "").strip()
            if prof_role:
                raw_role = prof_role
            elif name.lower() in {"erzähler", "gm", "dm", "narrator"}:
                raw_role = "gm"
            else:
                raw_role = "player_character"
        characters.append(
            SceneCharacter(
                name=name,
                role=raw_role,
                rig_hint=resolved_rig,
                species=resolved_species,
                state=str(ch.get("state") or "").strip(),
                costume_override=str(ch.get("costume_override") or "").strip(),
                staging=str(ch.get("staging") or "").strip(),
            )
        )

    props: list[SceneProp] = []
    seen_props: set[str] = set()
    for pr in parsed.get("props_needed") or []:
        if isinstance(pr, str):
            pid = slugify_id(pr.lower())
            if pid and pid not in seen_props:
                seen_props.add(pid)
                props.append(SceneProp(id=pid, name=pr.strip(), exists_in_library=pid in known_prop_set))
            continue
        if not isinstance(pr, dict):
            continue
        raw_pid = str(pr.get("id") or pr.get("name") or "").strip()
        if not raw_pid:
            continue
        pid = slugify_id(raw_pid.lower())
        if pid in seen_props:
            continue
        seen_props.add(pid)
        attach_raw = str(pr.get("attach") or "scene").strip().lower()
        attach = attach_raw if attach_raw in {"held", "scene", "screen"} else "scene"
        props.append(
            SceneProp(
                id=pid,
                name=str(pr.get("name") or raw_pid).strip(),
                description=str(pr.get("description") or "").strip(),
                holder=str(pr.get("holder") or "").strip(),
                attach=attach,
                exists_in_library=pid in known_prop_set,
            )
        )

    beats: list[VisualBeat] = []
    for idx, vb in enumerate(parsed.get("visual_beats") or [], start=1):
        if isinstance(vb, str):
            text = vb.strip()
            if text:
                beats.append(VisualBeat(id=f"B01.a{idx}", description=text, kind="other"))
            continue
        if not isinstance(vb, dict):
            continue
        desc = str(vb.get("description") or vb.get("text") or "").strip()
        if not desc:
            continue
        raw_kind = str(vb.get("kind") or "other").strip().lower()
        kind = raw_kind if raw_kind in STORYPIPE_ACTION_KINDS else "other"
        raw_bid = str(vb.get("id") or f"B01.a{idx}").strip()
        bid = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_bid).strip("_.-") or f"B01.a{idx}"
        beats.append(
            VisualBeat(
                id=bid,
                description=desc,
                kind=kind,
                line_id=str(vb.get("line_id") or "").strip(),
                actors=[str(a).strip() for a in (vb.get("actors") or []) if str(a).strip()],
            )
        )

    valid_line_ids = {ln.line_id for ln in clip.ordered_lines()}
    line_perfs: dict[str, LinePerformance] = {}
    raw_perfs = parsed.get("line_performances") or {}
    if isinstance(raw_perfs, dict):
        for lid, lpd in raw_perfs.items():
            lid_s = str(lid).strip()
            if valid_line_ids and lid_s not in valid_line_ids:
                continue
            if isinstance(lpd, str):
                p_clean = lpd.strip().lower()
                line_perfs[lid_s] = LinePerformance(
                    performance=p_clean if p_clean in perf_set else "neutral",
                )
            elif isinstance(lpd, dict):
                p_raw = str(lpd.get("performance") or "neutral").strip().lower()
                p_clean = p_raw if p_raw in perf_set else "neutral"
                d_raw = str(lpd.get("delivery_style") or "normal").strip().lower()
                d_clean = d_raw if d_raw in STORYPIPE_DELIVERY_STYLES else "normal"
                try:
                    intensity = max(0.0, min(1.0, float(lpd.get("delivery_intensity", 0.7))))
                except (TypeError, ValueError):
                    intensity = 0.7
                line_perfs[lid_s] = LinePerformance(
                    performance=p_clean,
                    delivery_style=d_clean,
                    delivery_intensity=round(intensity, 2),
                    note=str(lpd.get("note") or "").strip(),
                )

    for ln in clip.ordered_lines():
        if ln.line_id not in line_perfs:
            existing = (ln.performance or "neutral").strip().lower()
            line_perfs[ln.line_id] = LinePerformance(
                performance=existing if existing in perf_set else "neutral",
            )

    sc = SceneContext(
        background_id=bg_id,
        background_view=bg_view,
        background_exists_in_library=bg_exists,
        background_prompt=str(parsed.get("background_prompt") or "").strip(),
        summary=str(parsed.get("summary") or clip.reason or clip.title).strip(),
        direction=str(parsed.get("direction") or parsed.get("summary") or clip.reason or clip.title).strip(),
        mood=str(parsed.get("mood") or "").strip(),
        characters_in_scene=characters,
        props_needed=props,
        visual_beats=beats,
        line_performances=line_perfs,
        gm_context_excerpt=str(parsed.get("gm_context_excerpt") or "").strip(),
        source_window=source_window,
    )
    sc.apply_to_clip_lines(clip)
    return sc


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

    def _resolve_agent_dir(self) -> Path:
        raw = (self.config.agent_dir or "").strip()
        if raw:
            return Path(raw)
        return Path.cwd() / "agent_tasks"

    def _is_agent_mode(self) -> bool:
        return self._transport is None and (self.config.mode or "api").strip().lower() == "agent"

    def _run_agent_batch(
        self,
        tasks: list[tuple[str, str, str, str, dict[str, Any] | None]],
        *,
        stage: str,
    ) -> dict[str, Any]:
        """Resolve a batch of (task_id, task_type, system_prompt, user_prompt, metadata) via AgentTaskStore.

        Loads all already-completed valid responses; writes ALL missing/invalid prompts in one pass
        and raises AgentTasksPendingError if any task is still awaiting a response.
        """
        store = AgentTaskStore(self._resolve_agent_dir())
        loaded: dict[str, Any] = {}
        pending: list[dict[str, Any]] = []

        for task_id, task_type, system_prompt, user_prompt, metadata in tasks:
            parsed, err = store.load_response(task_id)
            if parsed is not None:
                loaded[task_id] = parsed
                continue
            info = store.write_prompt(
                task_id=task_id,
                task_type=task_type,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                metadata=metadata,
            )
            if err:
                info["error"] = err
            pending.append(info)

        if pending:
            store.write_instructions(
                pending,
                completed_count=len(loaded),
                stage=stage,
            )
            raise AgentTasksPendingError(
                store.agent_dir,
                pending,
                completed_count=len(loaded),
                stage=stage,
            )
        return loaded

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if self._transport is not None:
            return self._transport(system_prompt, user_prompt)

        mode = (self.config.mode or "api").strip().lower()
        if mode == "cli":
            return self._complete_cli(system_prompt, user_prompt)
        if mode == "agent":
            raise RuntimeError(
                "LLMClient.complete() cannot be called directly in agent mode; "
                "use tag_roles(), score_clips(), or extract_scene_context()."
            )

        base = self.config.base_url.rstrip("/")
        if "generativelanguage.googleapis.com" in base and "/openai" not in base:
            return self._complete_gemini_native(base, system_prompt, user_prompt)
        return self._complete_openai_compat(base, system_prompt, user_prompt)

    def _complete_cli(self, system_prompt: str, user_prompt: str) -> str:
        combined_prompt = (
            "=== SYSTEM INSTRUCTIONS ===\n"
            f"{system_prompt}\n\n"
            "IMPORTANT: Respond with strictly valid JSON only. "
            "Do not include explanations or text outside the JSON object.\n\n"
            "=== USER PROMPT ===\n"
            f"{user_prompt}\n"
        )
        tmp_path: str | None = None
        try:
            uses_file = "{prompt_file}" in (self.config.cli_command or "")
            if uses_file:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    suffix=".txt",
                    prefix="podclip_prompt_",
                    encoding="utf-8",
                    delete=False,
                ) as tf:
                    tf.write(combined_prompt)
                    tmp_path = tf.name
            argv, uses_prompt_file = build_cli_command(
                self.config.cli_command,
                model=self.config.model,
                prompt_file=tmp_path,
            )
            timeout = int(self.config.cli_timeout_seconds or self.config.timeout_seconds or 180)
            proc = subprocess.run(
                argv,
                input=None if uses_prompt_file else combined_prompt,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode != 0:
                stderr_excerpt = (proc.stderr or "").strip()[:500]
                raise RuntimeError(
                    f"LLM CLI command failed (exit {proc.returncode}): {' '.join(argv)}"
                    + (f" — {stderr_excerpt}" if stderr_excerpt else "")
                )
            return proc.stdout
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _complete_json(self, system_prompt: str, user_prompt: str) -> Any:
        """Execute complete() and parse JSON, retrying once on transient JSON parse failure in cli mode."""
        mode = (self.config.mode or "api").strip().lower()
        max_attempts = 2 if (self._transport is None and mode == "cli") else 1
        prompt = user_prompt
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            raw = self.complete(system_prompt, prompt)
            try:
                return extract_json_payload(raw)
            except json.JSONDecodeError as exc:
                last_err = exc
                if attempt + 1 < max_attempts:
                    prompt = (
                        user_prompt
                        + "\n\nPREVIOUS RESPONSE WAS NOT VALID JSON. "
                        "Return ONLY a single valid JSON object with no extra text."
                    )
        assert last_err is not None
        raise last_err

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
        character_profiles: dict[str, Any] | None = None,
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

        chunk_prompts: list[tuple[str, str, str, str, dict[str, Any] | None]] = []
        for ch in chunks:
            lines_text = "\n".join(
                f"{s.segment_id} [{s.start:.2f}-{s.end:.2f}] ({self._format_speaker_label(s.speaker_id, speaker_hints)}): {s.text}"
                for s in ch.segments
            )
            camp_line = f"Aktive Kampagne: {campaign_id}\n" if campaign_id else ""
            char_bible_block = _format_character_profiles(character_profiles)
            char_bible_line = (
                f"Serien-Charakter-Bibel (Single Source of Truth):\n{char_bible_block}\n"
                if char_bible_block
                else ""
            )
            user_prompt = (
                f"{camp_line}"
                f"{char_bible_line}"
                f"Bekannte Hauptcharaktere/Rollen: {', '.join(known_roles)}.\n"
                f"Echte Sprecher & Standard-Charakter-Hinweise (Voice-DB/Cast): {json.dumps(speaker_hints or {}, ensure_ascii=False)}.\n"
                "Tagge jede segment_id mit dem tatsächlich gesprochenen Charakter in dieser Zeile "
                "(z. B. 'Faruk', 'Borum', 'Gumo', 'Erzähler', 'NPC:<Name>' für Nebenfiguren, oder 'OOC').\n"
                'Gib JSON zurück im Format: {"roles": {"seg_0001": "Erzähler", ...}}\n\n'
                f"Transkript:\n{lines_text}"
            )
            task_id = f"tag_chunk_{ch.chunk_index + 1:03d}"
            chunk_prompts.append(
                (task_id, "tag_roles", system_prompt, user_prompt, {"chunk_index": ch.chunk_index})
            )

        if self._is_agent_mode():
            agent_results = self._run_agent_batch(chunk_prompts, stage="tag_roles")
            parsed_chunks = [agent_results[t[0]] for t in chunk_prompts]
        else:
            parsed_chunks = [self._complete_json(t[2], t[3]) for t in chunk_prompts]

        for parsed in parsed_chunks:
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

        chunk_prompts: list[tuple[str, str, str, str, dict[str, Any] | None]] = []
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
            task_id = f"score_chunk_{ch.chunk_index + 1:03d}"
            chunk_prompts.append(
                (task_id, "score_clips", system_prompt, user_prompt, {"chunk_index": ch.chunk_index})
            )

        if self._is_agent_mode():
            agent_results = self._run_agent_batch(chunk_prompts, stage="score_clips")
            parsed_chunks = [agent_results[t[0]] for t in chunk_prompts]
        else:
            parsed_chunks = [self._complete_json(t[2], t[3]) for t in chunk_prompts]

        for parsed in parsed_chunks:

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


    def _build_scene_context_prompts(
        self,
        clip: ClipCandidate,
        full_segments: list[TranscriptSegment],
        *,
        roles_map: dict[str, str],
        info_map: dict[str, dict[str, str]],
        known_backgrounds: list[str] | None,
        known_props: list[str] | None,
        perf_vocab: list[str],
        character_profiles: dict[str, Any] | None,
        lookback_seconds: float,
        lookahead_seconds: float,
        episode_title: str,
        default_background: str,
    ) -> tuple[str, str, list[float]]:
        all_clip_lines = clip.ordered_lines()
        main_lines = clip.lines or all_clip_lines
        clip_start = min(ln.start for ln in main_lines)
        clip_end = max(ln.end for ln in main_lines)
        win_start = max(0.0, clip_start - max(0.0, float(lookback_seconds)))
        win_end = clip_end + max(0.0, float(lookahead_seconds))
        source_window = [round(win_start, 2), round(win_end, 2)]

        pre_segs = [s for s in full_segments if s.end >= win_start and s.start < clip_start]
        post_segs = [s for s in full_segments if s.start > clip_end and s.start <= win_end]

        # Cap pre-context cleanly so prompt stays focused and well under token limits
        def _fmt_seg(s: TranscriptSegment) -> str:
            spk = (info_map.get(s.speaker_id) or {}).get("speaker_name", s.speaker_id)
            role = roles_map.get(s.segment_id) or (info_map.get(s.speaker_id) or {}).get("character", "")
            label = f"{spk} ({role})" if role and role != spk else spk
            return f"[{s.start:.1f}-{s.end:.1f}] {label}: {s.text.strip()}"

        pre_lines_txt: list[str] = []
        pre_chars = 0
        for seg in reversed(pre_segs):
            line_txt = _fmt_seg(seg)
            if pre_chars + len(line_txt) > 12000 and pre_lines_txt:
                break
            pre_lines_txt.append(line_txt)
            pre_chars += len(line_txt) + 1
        pre_lines_txt.reverse()

        post_lines_txt = [_fmt_seg(seg) for seg in post_segs[:20]]
        clip_lines_txt = [
            f"{ln.line_id} [{ln.start:.1f}-{ln.end:.1f}] "
            f"{ln.speaker_name} (role={ln.role}, char={ln.effective_character}"
            f"{', COLD_OPEN' if ln.is_cold_open else ''}): {ln.text.strip()}"
            for ln in all_clip_lines
        ]

        bg_hint = (
            f"Bekannte StoryPipe-Hintergründe (nur wiederverwenden, wenn der Ort wirklich passt): "
            f"{json.dumps(known_backgrounds, ensure_ascii=False)}"
            if known_backgrounds
            else "Kein fester Hintergrund-Katalog vorgegeben — erfinde einen klaren, deskriptiven snake_case-Slug (z.B. snowy_forest_clearing, icy_cave_battle, tavern_cellar)."
        )
        prop_hint = (
            f"Bekannte StoryPipe-Props: {json.dumps(known_props, ensure_ascii=False)}"
            if known_props
            else "Erfinde für jedes visuell wichtige Objekt/Prop einen klaren snake_case-Slug (z.B. lipstick, wooden_club, tattered_cloak)."
        )
        char_bible_text = _format_character_profiles(character_profiles)
        char_bible_hint = (
            "=== SERIES CHARACTER BIBLE (Single Source of Truth — Spezies, Aussehen & Rigs ZWINGEND einhalten!) ===\n"
            f"{char_bible_text}\n"
            if char_bible_text
            else ""
        )

        system_prompt = (
            "Du bist ein erfahrener Storyboard- & Animation-Director für animierte Tabletop-/Podcast-Shorts (StoryPipe v3). "
            "Deine Aufgabe ist es, aus dem umliegenden Episoden-Transkript (insbesondere den Beschreibungen des Game Masters / Erzählers "
            "VOR und WÄHREND der Szene) einen vollständigen, produktionsreifen Szenen-Kontext zu extrahieren, "
            "damit ein Animations-Tool die Szene ohne Raten bauen kann.\n"
            "Wichtige Regeln:\n"
            "1. Leite Ort, Wetter, Beleuchtung, Gegner/NPCs, körperlichen Zustand der Figuren (z.B. nackt, verletzt, frierend, gefesselt) "
            "und Props KONKRET aus dem Transkript ab — nutze niemals generische Platzhalter wie 'tavern_main', wenn die Szene z.B. im Schnee, "
            "in einer Höhle oder auf einem Schlachtfeld spielt.\n"
            "2. 'background_prompt' soll eine präzise, bildhafte englische Beschreibung für einen 2D-Cartoon-Hintergrund sein "
            "(Setting, Terrain/Architektur, Licht, Wetter/Tageszeit, Stimmung, Kamera-Framing).\n"
            "3. 'direction' soll eine konkrete Regieanweisung für StoryPipe sein (Wer steht wo, was passiert visuell, Timing der Gags/Aktionen).\n"
            "4. 'characters_in_scene' listet ALLE anwesenden Figuren (Spielercharaktere, Erzähler/GM nur falls wirklich im Bild, sowie nicht-sprechende Gegner/NPCs/Kreaturen) "
            "inkl. körperlichem Zustand, etwaigen Kostüm-Overrides und Staging. "
            "Übernimm Spezies, Körperform und Aussehen ZWINGEND exakt aus der SERIES CHARACTER BIBLE (falls vorhanden) — erfinde niemals abweichende Spezies wie 'human' oder 'goblin' für registrierte Figuren!\n"
            "5. 'props_needed' listet alle Objekte/Props, die im Bild vorkommen müssen (z.B. Lippenstift, Keule, Waffen, Fackel, Monster).\n"
            "6. 'visual_beats' listet 3-7 konkrete visuelle Aktionen/Gags/Reaktionen mit StoryPipe-kind "
            "(camera|effect|expression|gesture|look|movement|other|pose|prop|sound|static).\n"
            f"7. 'line_performances' vergibt für JEDE line_id des Clips eine passende 'performance' strikt aus dieser Liste: "
            f"{json.dumps(perf_vocab, ensure_ascii=False)} "
            "sowie 'delivery_style' aus ['normal', 'soft', 'whisper', 'loud', 'shout'] und 'delivery_intensity' (0.0-1.0).\n"
            "Antworte AUSSCHLIESSLICH mit validem JSON."
        )

        user_prompt = (
            f"Episode: {episode_title or '(unbekannt)'}\n"
            f"Clip-ID: {clip.clip_id} | Titel: {clip.title}\n"
            f"Clip-Grund: {clip.reason}\n"
            f"{bg_hint}\n"
            f"{prop_hint}\n"
            f"{char_bible_hint}\n"
            "Gib JSON in genau diesem Format zurück:\n"
            "{\n"
            '  "background_id": "snake_case_slug",\n'
            '  "background_view": "establishing",\n'
            '  "background_prompt": "Detailed 2D cartoon background description in English (setting, terrain, lighting, weather, atmosphere, framing)",\n'
            '  "summary": "Kurze prägnante Zusammenfassung was laut GM-Kontext in der Szene passiert",\n'
            '  "direction": "Konkrete StoryPipe-Regieanweisung: Staging, physische Zustände, visuelle Aktionen, Kamera- & Comedy-Beats",\n'
            '  "mood": "kurzer_stimmungs_tag",\n'
            '  "gm_context_excerpt": "Kurze Zusammenfassung der entscheidenden GM-/Kontext-Hinweise aus dem Vorlauf",\n'
            '  "characters_in_scene": [\n'
            "    {\n"
            '      "name": "CharacterName",\n'
            '      "role": "player_character",\n'
            '      "species": "from_character_bible",\n'
            '      "state": "physical/emotional state from context",\n'
            '      "costume_override": "optional wardrobe/outfit override or empty string",\n'
            '      "staging": "where they stand and what they do visually"\n'
            "    }\n"
            "  ],\n"
            '  "props_needed": [\n'
            "    {\n"
            '      "id": "prop_slug",\n'
            '      "name": "Prop Name",\n'
            '      "description": "Visual description for 2D cartoon asset generation",\n'
            '      "holder": "Character name or scene",\n'
            '      "attach": "held"\n'
            "    }\n"
            "  ],\n"
            '  "visual_beats": [\n'
            "    {\n"
            '      "id": "B01.a1",\n'
            '      "line_id": "clip_line_id_or_empty",\n'
            '      "kind": "gesture",\n'
            '      "description": "Concrete visual beat or gag",\n'
            '      "actors": ["Faruk"]\n'
            "    }\n"
            "  ],\n"
            '  "line_performances": {\n'
            '    "LINE_ID": {"performance": "manic", "delivery_style": "loud", "delivery_intensity": 0.85, "note": "short acting note"}\n'
            "  }\n"
            "}\n\n"
            "=== PRE-SCENE CONTEXT (GM & Spieler direkt vor dem Clip) ===\n"
            + ("\n".join(pre_lines_txt) if pre_lines_txt else "(kein Vorlauf vorhanden)")
            + "\n\n=== CLIP DIALOGUE LINES (diese Zeilen werden animiert) ===\n"
            + "\n".join(clip_lines_txt)
            + (
                "\n\n=== POST-SCENE CONTEXT (direkt danach) ===\n" + "\n".join(post_lines_txt)
                if post_lines_txt
                else ""
            )
        )

        return system_prompt, user_prompt, source_window

    def extract_scene_context(
        self,
        clip: ClipCandidate,
        full_segments: list[TranscriptSegment],
        *,
        roles: dict[str, str] | None = None,
        speaker_info: dict[str, dict[str, str]] | None = None,
        known_backgrounds: list[str] | None = None,
        known_props: list[str] | None = None,
        allowed_performances: list[str] | None = None,
        character_profiles: dict[str, Any] | None = None,
        lookback_seconds: float = 300.0,
        lookahead_seconds: float = 30.0,
        episode_title: str = "",
        default_background: str = "tavern_main",
    ) -> SceneContext:
        """Extract rich visual scene context (setting, staging, props, character states, performances)
        from the surrounding episode transcript—especially GM/narrator environmental descriptions."""
        all_clip_lines = clip.ordered_lines()
        if not all_clip_lines:
            return build_fallback_scene_context(clip, default_background=default_background)

        perf_vocab = list(allowed_performances or DEFAULT_STORYPIPE_PERFORMANCES)
        system_prompt, user_prompt, source_window = self._build_scene_context_prompts(
            clip,
            full_segments,
            roles_map=roles or {},
            info_map=speaker_info or {},
            known_backgrounds=known_backgrounds,
            known_props=known_props,
            perf_vocab=perf_vocab,
            character_profiles=character_profiles,
            lookback_seconds=lookback_seconds,
            lookahead_seconds=lookahead_seconds,
            episode_title=episode_title,
            default_background=default_background,
        )
        if self._is_agent_mode():
            task_id = f"scene_{slugify_id(clip.clip_id)}"
            agent_results = self._run_agent_batch(
                [(task_id, "extract_scene_context", system_prompt, user_prompt, {"clip_id": clip.clip_id})],
                stage="extract_scene_context",
            )
            parsed = agent_results[task_id]
        else:
            parsed = self._complete_json(system_prompt, user_prompt)
        return parse_scene_context_response(
            parsed,
            clip,
            known_backgrounds=known_backgrounds,
            known_props=known_props,
            allowed_performances=perf_vocab,
            character_profiles=character_profiles,
            default_background=default_background,
            source_window=source_window,
        )

    def extract_scene_contexts_batch(
        self,
        clips: list[ClipCandidate],
        full_segments: list[TranscriptSegment],
        *,
        roles: dict[str, str] | None = None,
        speaker_info: dict[str, dict[str, str]] | None = None,
        known_backgrounds: list[str] | None = None,
        known_props: list[str] | None = None,
        allowed_performances: list[str] | None = None,
        character_profiles: dict[str, Any] | None = None,
        lookback_seconds: float = 300.0,
        lookahead_seconds: float = 30.0,
        episode_title: str = "",
        default_background: str = "tavern_main",
    ) -> dict[str, SceneContext]:
        """Batch-extract SceneContext for multiple clips (writes all missing prompts at once in agent mode)."""
        if not self._is_agent_mode():
            out: dict[str, SceneContext] = {}
            for clip in clips:
                out[clip.clip_id] = self.extract_scene_context(
                    clip,
                    full_segments,
                    roles=roles,
                    speaker_info=speaker_info,
                    known_backgrounds=known_backgrounds,
                    known_props=known_props,
                    allowed_performances=allowed_performances,
                    character_profiles=character_profiles,
                    lookback_seconds=lookback_seconds,
                    lookahead_seconds=lookahead_seconds,
                    episode_title=episode_title,
                    default_background=default_background,
                )
            return out

        # Build prompts for all clips first so agent mode writes all missing prompts in one batch
        results: dict[str, SceneContext] = {}
        batch_specs: list[tuple[ClipCandidate, str, list[float], list[str]]] = []
        agent_tasks: list[tuple[str, str, str, str, dict[str, Any] | None]] = []

        perf_vocab = list(allowed_performances or DEFAULT_STORYPIPE_PERFORMANCES)
        roles_map = roles or {}
        info_map = speaker_info or {}

        for clip in clips:
            all_clip_lines = clip.ordered_lines()
            if not all_clip_lines:
                results[clip.clip_id] = build_fallback_scene_context(
                    clip, default_background=default_background
                )
                continue
            sys_p, usr_p, src_win = self._build_scene_context_prompts(
                clip,
                full_segments,
                roles_map=roles_map,
                info_map=info_map,
                known_backgrounds=known_backgrounds,
                known_props=known_props,
                perf_vocab=perf_vocab,
                character_profiles=character_profiles,
                lookback_seconds=lookback_seconds,
                lookahead_seconds=lookahead_seconds,
                episode_title=episode_title,
                default_background=default_background,
            )
            task_id = f"scene_{slugify_id(clip.clip_id)}"
            batch_specs.append((clip, task_id, src_win, perf_vocab))
            agent_tasks.append(
                (task_id, "extract_scene_context", sys_p, usr_p, {"clip_id": clip.clip_id})
            )

        if agent_tasks:
            agent_results = self._run_agent_batch(agent_tasks, stage="extract_scene_context")
            for clip, task_id, src_win, p_vocab in batch_specs:
                results[clip.clip_id] = parse_scene_context_response(
                    agent_results[task_id],
                    clip,
                    known_backgrounds=known_backgrounds,
                    known_props=known_props,
                    allowed_performances=p_vocab,
                    character_profiles=character_profiles,
                    default_background=default_background,
                    source_window=src_win,
                )
        return results
