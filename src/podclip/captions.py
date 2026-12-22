"""Word-chunk caption logic ported from StoryPipe (timeline.py + align.py).

Shared between StoryPipe v3 explicit caption ranges and the v2 9:16 video_clip exporter.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from .manifest import ClipLine, WordTiming

WORD_RE = re.compile(r"[^\W_](?:[^\W_]|['’\-])*")

DEFAULT_CAPTION_CONFIG: dict[str, Any] = {
    "chunk_words": (2, 5),
    "max_lines": 2,
    "max_chars_per_line": 28,
    "standalone_words": [],
    "emphasis": {},
    "hold_after_ms": 250,
}


@dataclass
class CaptionChunk:
    text: str
    lines: list[str]
    start: float
    end: float
    word_start: int
    word_end: int
    emphasis: str = "normal"  # "normal" | "punch"
    speaker: str = ""
    line_id: str = ""
    words: list[dict[str, Any]] = field(default_factory=list)


def tokens(text: str) -> list[str]:
    """Tokenize dialogue text using StoryPipe's exact WORD_RE."""
    return WORD_RE.findall(text)


def norm(word: str) -> str:
    """Normalize a word for emphasis/standalone lookup (StoryPipe align.py norm)."""
    folded = "".join(
        c for c in unicodedata.normalize("NFKD", word.lower()) if not unicodedata.combining(c)
    )
    return re.sub(r"[^a-z0-9]", "", folded.replace("ß", "ss"))


def wrap(words: list[str], max_chars: int) -> list[str]:
    """Greedy line wrap identical to StoryPipe timeline.py wrap."""
    lines: list[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_chars:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def chunk_words(words: list[dict[str, Any]], cap: dict[str, Any] | None = None) -> list[list[dict[str, Any]]]:
    """Group timed words into readable 2-5 word caption chunks (StoryPipe timeline.py chunk_words)."""
    cfg = {**DEFAULT_CAPTION_CONFIG, **(cap or {})}
    lo, hi = cfg["chunk_words"]
    stand = {norm(w) for w in cfg.get("standalone_words", [])}
    max_chars = int(cfg["max_chars_per_line"])
    max_lines = int(cfg["max_lines"])

    def fits(ws: list[dict[str, Any]]) -> bool:
        ls = wrap([w["text"] for w in ws], max_chars)
        return len(ls) <= max_lines and all(len(x) <= max_chars for x in ls)

    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for w in words:
        if norm(w["text"]) in stand:
            if cur:
                chunks.append(cur)
            chunks.append([w])
            cur = []
            continue
        if cur and (len(cur) >= hi or not fits(cur + [w])):
            chunks.append(cur)
            cur = []
        cur.append(w)
        if len(cur) >= lo and re.search(r"[.!?,;:]$", w["text"]):
            chunks.append(cur)
            cur = []
    if cur:
        if (
            len(cur) < lo
            and chunks
            and norm(chunks[-1][-1]["text"]) not in stand
            and len(chunks[-1]) + len(cur) <= hi
            and fits(chunks[-1] + cur)
        ):
            chunks[-1] = chunks[-1] + cur
        else:
            chunks.append(cur)

    out: list[list[dict[str, Any]]] = []
    for c in chunks:
        if (
            len(c) == 1
            and out
            and norm(c[0]["text"]) not in stand
            and norm(out[-1][-1]["text"]) not in stand
            and len(out[-1]) >= 3
        ):
            prev = out[-1]
            if fits(prev[-1:] + c) and not re.search(r"[.!?]$", prev[-1]["text"]):
                out[-1] = prev[:-1]
                c = prev[-1:] + c
        out.append(c)
    return out


def _interpolate_word_timings(line: ClipLine) -> list[WordTiming]:
    raw_words = line.text.split()
    if not raw_words:
        return []
    duration = max(0.05, line.end - line.start)
    step = duration / len(raw_words)
    return [
        WordTiming(
            word=w,
            start=round(line.start + i * step, 4),
            end=round(line.start + (i + 1) * step, 4),
        )
        for i, w in enumerate(raw_words)
    ]


def build_caption_chunks(
    lines: list[ClipLine],
    cap_config: dict[str, Any] | None = None,
    rebase_to_zero: bool = True,
) -> list[CaptionChunk]:
    """Build timed StoryPipe-style caption chunks across a sequence of ClipLines."""
    cfg = {**DEFAULT_CAPTION_CONFIG, **(cap_config or {})}
    emph_words = {norm(k) for k in cfg.get("emphasis", {})}
    stand_words = {norm(w) for w in cfg.get("standalone_words", [])}
    max_chars = int(cfg["max_chars_per_line"])

    chunks_out: list[CaptionChunk] = []
    cursor = 0.0

    for ln in lines:
        w_list = ln.words if ln.words else _interpolate_word_timings(ln)
        if not w_list:
            continue
        line_start_ref = w_list[0].start
        line_dur = max(0.05, (w_list[-1].end - line_start_ref) if w_list else (ln.end - ln.start))

        word_dicts = []
        for idx, wt in enumerate(w_list):
            if rebase_to_zero:
                s = cursor + max(0.0, wt.start - line_start_ref)
                e = cursor + max(0.0, wt.end - line_start_ref)
            else:
                s, e = wt.start, wt.end
            word_dicts.append({"text": wt.word, "start": s, "end": max(s + 0.02, e), "idx": idx})

        grouped = chunk_words(word_dicts, cfg)
        for grp in grouped:
            texts = [w["text"] for w in grp]
            is_punch = any(norm(t) in emph_words or norm(t) in stand_words for t in texts)
            chunks_out.append(
                CaptionChunk(
                    text=" ".join(texts),
                    lines=wrap(texts, max_chars),
                    start=round(grp[0]["start"], 3),
                    end=round(grp[-1]["end"], 3),
                    word_start=grp[0]["idx"],
                    word_end=grp[-1]["idx"] + 1,
                    emphasis="punch" if is_punch else "normal",
                    speaker=ln.effective_character,
                    line_id=ln.line_id,
                    words=[
                        {
                            "text": w["text"],
                            "start": round(float(w["start"]), 3),
                            "end": round(float(w["end"]), 3),
                        }
                        for w in grp
                    ],
                )
            )
        cursor += line_dur

    return chunks_out


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def chunks_to_srt(chunks: list[CaptionChunk]) -> str:
    """Render CaptionChunks into standard SRT subtitle text."""
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        start_ts = format_srt_timestamp(ch.start)
        end_ts = format_srt_timestamp(ch.end)
        body = "\n".join(ch.lines) if ch.lines else ch.text
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{body}\n")
    return "\n".join(blocks)
