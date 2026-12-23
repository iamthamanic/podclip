"""File-based LLM handoff for IDE / local coding agents (Antigravity, Cursor, Claude Code, etc.).

Allows running podclip with zero LLM API keys by writing deterministic JSON prompt tasks into
<agent_dir>/prompts/<task_id>.json and reading completed JSON answers from
<agent_dir>/responses/<task_id>.json.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_HINTS: dict[str, str] = {
    "tag_roles": (
        '{"roles": {"seg_0001": "CharacterName", "seg_0002": "Erzähler", '
        '"seg_0003": "NPC:Wirt", "seg_0004": "OOC"}}'
    ),
    "score_clips": (
        '{"clips": [{"title": "Short title", "score": 8.7, "reason": "Why it works", '
        '"segment_ids": ["seg_0001", "seg_0002"], '
        '"cold_open": {"segment_id": "seg_0099", "reason": "Punch hook"} | null, '
        '"visual_cues": [{"start": 10.0, "end": 12.0, "type": "punch_zoom", "intensity": 0.12}]}]}'
    ),
    "extract_scene_context": (
        '{"background_id": "location_slug", "background_view": "establishing", '
        '"background_prompt": "...", "summary": "...", "direction": "...", "mood": "...", '
        '"gm_context_excerpt": "...", "characters_in_scene": [...], "props_needed": [...], '
        '"visual_beats": [...], "line_performances": {"LINE_ID": {"performance": "neutral", '
        '"delivery_style": "normal", "delivery_intensity": 0.5, "note": ""}}}'
    ),
}


def extract_json_payload(text: str) -> Any:
    """Robustly extract JSON from an LLM or CLI response (handles fences and preamble text)."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback for CLIs that print a banner/status line before or after the JSON payload.
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start = cleaned.find(open_ch)
            end = cleaned.rfind(close_ch)
            if start != -1 and end > start:
                candidate = cleaned[start : end + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    continue
        raise


class AgentTasksPendingError(RuntimeError):
    """Raised in --llm-mode agent when one or more prompt tasks await agent JSON responses."""

    def __init__(
        self,
        agent_dir: Path,
        pending_tasks: list[dict[str, Any]],
        *,
        completed_count: int = 0,
        stage: str = "llm",
    ) -> None:
        self.agent_dir = Path(agent_dir)
        self.pending_tasks = list(pending_tasks)
        self.completed_count = int(completed_count)
        self.stage = stage
        ids_preview = ", ".join(t["task_id"] for t in self.pending_tasks[:8])
        if len(self.pending_tasks) > 8:
            ids_preview += f", ... (+{len(self.pending_tasks) - 8} more)"
        super().__init__(
            f"Agent mode paused ({stage}): {len(self.pending_tasks)} pending task(s), "
            f"{self.completed_count} completed. Prompts written to {self.agent_dir / 'prompts'} "
            f"[{ids_preview}]. See {self.agent_dir / 'AGENT_INSTRUCTIONS.md'}."
        )


class AgentTaskStore:
    """Manages deterministic prompt/response JSON files for agent-mode execution."""

    def __init__(self, agent_dir: str | Path) -> None:
        self.agent_dir = Path(agent_dir)
        self.prompts_dir = self.agent_dir / "prompts"
        self.responses_dir = self.agent_dir / "responses"
        self.instructions_path = self.agent_dir / "AGENT_INSTRUCTIONS.md"

    def ensure_dirs(self) -> None:
        self.prompts_dir.mkdir(parents=True, exist_ok=True)
        self.responses_dir.mkdir(parents=True, exist_ok=True)

    def prompt_path(self, task_id: str) -> Path:
        return self.prompts_dir / f"{task_id}.json"

    def response_path(self, task_id: str) -> Path:
        return self.responses_dir / f"{task_id}.json"

    def load_response(self, task_id: str) -> tuple[Any | None, str | None]:
        """Return (parsed_payload, None) if valid, (None, None) if missing, (None, err) if invalid."""
        rpath = self.response_path(task_id)
        if not rpath.is_file():
            return None, None
        try:
            raw = rpath.read_text(encoding="utf-8")
            parsed = extract_json_payload(raw)
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        if not isinstance(parsed, dict):
            return None, f"Expected a JSON object, got {type(parsed).__name__}"
        return parsed, None

    def write_prompt(
        self,
        *,
        task_id: str,
        task_type: str,
        system_prompt: str,
        user_prompt: str,
        output_schema_hint: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.ensure_dirs()
        expected_resp = self.response_path(task_id)
        payload: dict[str, Any] = {
            "task_id": task_id,
            "task_type": task_type,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "expected_response_path": str(expected_resp),
            "output_schema_hint": output_schema_hint or SCHEMA_HINTS.get(task_type, "{}"),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if metadata:
            payload["metadata"] = metadata
        ppath = self.prompt_path(task_id)
        ppath.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "task_id": task_id,
            "task_type": task_type,
            "prompt_path": str(ppath),
            "expected_response_path": str(expected_resp),
        }

    def write_instructions(
        self,
        pending_tasks: list[dict[str, Any]],
        *,
        completed_count: int = 0,
        stage: str = "llm",
        command_hint: str | None = None,
    ) -> Path:
        self.ensure_dirs()
        lines: list[str] = [
            "# Podclip Agent Handoff Instructions",
            "",
            f"- **Stage:** `{stage}`",
            f"- **Agent directory:** `{self.agent_dir}`",
            f"- **Completed tasks:** {completed_count}",
            f"- **Pending tasks:** {len(pending_tasks)}",
            "",
            "## How to complete this stage",
            "",
            "1. For each pending task listed below, read its prompt JSON file in `prompts/`.",
            "2. Follow its `system_prompt` and `user_prompt` carefully.",
            "3. Write **only valid JSON** matching `output_schema_hint` to the task's `expected_response_path` in `responses/`.",
            f"4. (Optional) Validate your responses with:\n\n```bash\npodclip agent-status {self.agent_dir}\n```",
            "5. Re-run the exact same `podclip` command to consume the responses and continue.",
        ]
        if command_hint:
            lines.extend(["", f"Suggested command: `{command_hint}`"])
        lines.extend(["", "## Pending tasks", ""])
        for item in pending_tasks:
            tid = item["task_id"]
            ttype = item.get("task_type", stage)
            err = item.get("error")
            err_suffix = f" _(previous response invalid: {err})_" if err else ""
            lines.append(
                f"- `{tid}` (`{ttype}`): read `prompts/{tid}.json` -> write `responses/{tid}.json`{err_suffix}"
            )
        lines.append("")
        self.instructions_path.write_text("\n".join(lines), encoding="utf-8")
        return self.instructions_path

    def inspect_status(self) -> dict[str, Any]:
        """Inspect all prompt/response files in agent_dir and validate written JSON responses."""
        prompt_files = sorted(self.prompts_dir.glob("*.json")) if self.prompts_dir.is_dir() else []
        completed: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        invalid: list[dict[str, Any]] = []

        for ppath in prompt_files:
            task_id = ppath.stem
            task_type = "unknown"
            try:
                p_data = json.loads(ppath.read_text(encoding="utf-8"))
                task_id = str(p_data.get("task_id") or task_id)
                task_type = str(p_data.get("task_type") or task_type)
            except Exception:
                pass

            parsed, err = self.load_response(task_id)
            entry = {
                "task_id": task_id,
                "task_type": task_type,
                "prompt_path": str(ppath),
                "response_path": str(self.response_path(task_id)),
            }
            if parsed is not None:
                completed.append(entry)
            elif err is not None:
                entry["error"] = err
                invalid.append(entry)
            else:
                pending.append(entry)

        return {
            "agent_dir": str(self.agent_dir),
            "total": len(prompt_files),
            "completed": completed,
            "pending": pending,
            "invalid": invalid,
            "ready": len(pending) == 0 and len(invalid) == 0,
        }


def format_agent_status(status: dict[str, Any]) -> str:
    """Format an AgentTaskStore.inspect_status() dict as a concise human-readable report."""
    lines = [
        f"Agent tasks directory: {status['agent_dir']}",
        (
            f"Total: {status['total']} | "
            f"Completed: {len(status['completed'])} | "
            f"Pending: {len(status['pending'])} | "
            f"Invalid: {len(status['invalid'])}"
        ),
    ]
    if status["pending"]:
        lines.append("Pending:")
        for t in status["pending"]:
            lines.append(f"  - {t['task_id']} ({t['task_type']}) -> {t['response_path']}")
    if status["invalid"]:
        lines.append("Invalid responses:")
        for t in status["invalid"]:
            lines.append(f"  - {t['task_id']} ({t['task_type']}): {t.get('error', 'invalid JSON')}")
    if status["completed"]:
        lines.append("Completed:")
        for t in status["completed"]:
            lines.append(f"  - {t['task_id']} ({t['task_type']})")
    return "\n".join(lines)
