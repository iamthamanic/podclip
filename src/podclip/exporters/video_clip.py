"""Video Clip Exporter (9:16 Active-Speaker MP4 renderer + StoryPipe safe-zone captions & overlays)."""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..active_speaker import ActiveSpeakerPlan, CropInterval, plan_active_speaker_crops
from ..hardware_encode import build_encoder_args, get_best_encoder, get_optimal_render_workers
from ..captions import CaptionChunk, build_caption_chunks, chunks_to_srt
from ..config import PodclipConfig, VideoClipConfig
from ..ingest import slugify_id
from ..manifest import ClipCandidate, ClipLine, ClipManifest, ClipSegment, WordTiming
from ..overlays import (
    OverlayEvent,
    SafeZone,
    build_speaker_badge_specs,
    render_hook_card_png,
    render_speaker_badge_png,
    resolve_hook_caption_text,
)
from .base import ExportResult, Exporter

logger = logging.getLogger(__name__)


def _has_video_stream(media_path: Path) -> bool:
    """Return True if media_path contains a real video stream (ignoring audio album-art attached_pic)."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v",
            "-show_entries",
            "stream=codec_type,codec_name:stream_disposition=attached_pic",
            "-of",
            "json",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return False
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return False
    for stream in data.get("streams") or []:
        disp = stream.get("disposition") or {}
        if int(disp.get("attached_pic") or 0) == 1:
            continue
        if stream.get("codec_type") == "video":
            return True
    return False


def _resolve_clip_segments(clip: ClipCandidate) -> list[ClipSegment]:
    """Return ordered playback segments (cold_open first if present, then main)."""
    if clip.segments:
        return [
            ClipSegment(
                start=max(0.0, float(seg.start)),
                end=max(float(seg.start) + 0.05, float(seg.end)),
                kind=seg.kind,
            )
            for seg in clip.segments
        ]
    segs: list[ClipSegment] = []
    if clip.cold_open and clip.cold_open.lines:
        co_start = max(0.0, min(ln.start for ln in clip.cold_open.lines))
        co_end = max(co_start + 0.05, max(ln.end for ln in clip.cold_open.lines))
        segs.append(ClipSegment(start=co_start, end=co_end, kind="cold_open"))
    if clip.lines:
        main_start = max(0.0, min(ln.start for ln in clip.lines))
        main_end = max(main_start + 0.05, max(ln.end for ln in clip.lines))
        segs.append(ClipSegment(start=main_start, end=main_end, kind="main"))
    return segs


def _safe_zone_from_config(vc_cfg: VideoClipConfig) -> SafeZone:
    base = SafeZone(
        left=int(getattr(vc_cfg, "safe_zone_left", 90)),
        top=int(getattr(vc_cfg, "safe_zone_top", 280)),
        right=int(getattr(vc_cfg, "safe_zone_right", 890)),
        bottom=int(getattr(vc_cfg, "safe_zone_bottom", 1248)),
        canvas_width=1080,
        canvas_height=1920,
    )
    return base.scaled(vc_cfg.width, vc_cfg.height)


def _coerce_transcript_segment(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    return {
        "segment_id": getattr(raw, "segment_id", ""),
        "start": float(getattr(raw, "start", 0.0)),
        "end": float(getattr(raw, "end", 0.0)),
        "text": str(getattr(raw, "text", "")),
        "speaker_id": str(getattr(raw, "speaker_id", "SPEAKER_00")),
        "words": [
            {"word": w.word, "start": float(w.start), "end": float(w.end)}
            for w in (getattr(raw, "words", None) or [])
        ],
    }


def backfill_segment_lines(
    existing_lines: list[ClipLine],
    seg: ClipSegment,
    transcript_segments: list[Any] | None,
    *,
    clip_id: str,
    is_cold_open: bool,
) -> list[ClipLine]:
    """Ensure 100% of spoken segments overlapping [seg.start, seg.end] are present in chronological order.

    Preserves existing ClipLines (with their speaker/character metadata) and backfills any
    intermediate spoken segments that were omitted from sparse LLM segment_ids lists.
    """
    lines = sorted(existing_lines, key=lambda ln: (ln.start, ln.end))
    if not transcript_segments:
        return lines

    out: list[ClipLine] = list(lines)
    idx_counter = len(out) + 1
    for raw in transcript_segments:
        ts = _coerce_transcript_segment(raw)
        t_start = float(ts.get("start", 0.0))
        t_end = float(ts.get("end", 0.0))
        text = str(ts.get("text") or "").strip()
        if not text:
            continue
        if not (t_end > seg.start + 0.05 and t_start < seg.end - 0.05):
            continue
        # Skip if already covered by an existing line (substantial time overlap)
        already_covered = any(
            (min(ln.end, t_end) - max(ln.start, t_start)) >= 0.4 * max(0.05, min(ln.end - ln.start, t_end - t_start))
            for ln in out
        )
        if already_covered:
            continue

        raw_words = ts.get("words") or []
        words = [
            WordTiming(
                word=str(w["word"]).strip(),
                start=float(w["start"]),
                end=float(w["end"]),
            )
            for w in raw_words
            if str(w.get("word") or "").strip()
        ]
        # Inherit nearest existing line's speaker metadata only if speaker_id matches
        spk_id = str(ts.get("speaker_id") or "SPEAKER_00")
        prefix = "CO" if is_cold_open else "BF"
        out.append(
            ClipLine(
                line_id=f"{clip_id}_{prefix}{idx_counter:03d}",
                speaker_id=spk_id,
                text=text,
                start=t_start,
                end=t_end,
                words=words,
                is_cold_open=is_cold_open,
            )
        )
        idx_counter += 1

    out.sort(key=lambda ln: (ln.start, ln.end))
    return out


def _build_segment_aligned_captions(
    clip: ClipCandidate,
    segments: list[ClipSegment],
    cap_cfg: dict[str, Any],
    *,
    transcript_segments: list[Any] | None = None,
) -> list[CaptionChunk]:
    """Build 100%-coverage caption chunks aligned to the continuous concatenated segment timeline."""
    if not segments:
        return build_caption_chunks(clip.ordered_lines(exclude_ooc=False), cap_config=cap_cfg, rebase_to_zero=True)

    chunks_out: list[CaptionChunk] = []
    offset = 0.0

    for seg in segments:
        seg_dur = max(0.05, seg.end - seg.start)
        if seg.kind == "cold_open":
            base_lines: list[ClipLine] = list(clip.cold_open.lines) if clip.cold_open else []
        else:
            base_lines = list(clip.lines)

        seg_lines = backfill_segment_lines(
            base_lines,
            seg,
            transcript_segments,
            clip_id=clip.clip_id,
            is_cold_open=(seg.kind == "cold_open"),
        )

        if seg_lines:
            raw_chunks = build_caption_chunks(seg_lines, cap_config=cap_cfg, rebase_to_zero=False)
            for ch in raw_chunks:
                rel_start = max(0.0, min(seg_dur - 0.05, ch.start - seg.start))
                rel_end = max(rel_start + 0.06, min(seg_dur, ch.end - seg.start))
                shifted_words: list[dict[str, Any]] = []
                for w in ch.words:
                    ws = max(rel_start, min(rel_end - 0.02, float(w["start"]) - seg.start))
                    we = max(ws + 0.02, min(rel_end, float(w["end"]) - seg.start))
                    shifted_words.append(
                        {
                            "text": str(w["text"]),
                            "start": round(offset + ws, 3),
                            "end": round(offset + we, 3),
                        }
                    )
                chunks_out.append(
                    CaptionChunk(
                        text=ch.text,
                        lines=list(ch.lines),
                        start=round(offset + rel_start, 3),
                        end=round(offset + rel_end, 3),
                        word_start=ch.word_start,
                        word_end=ch.word_end,
                        emphasis=ch.emphasis,
                        speaker=ch.speaker,
                        line_id=ch.line_id,
                        words=shifted_words,
                    )
                )
        offset += seg_dur

    # Prevent any overlapping ASS subtitle events while preserving 100% of chunks
    chunks_out.sort(key=lambda ch: (ch.start, ch.end))
    for i in range(1, len(chunks_out)):
        prev = chunks_out[i - 1]
        cur = chunks_out[i]
        if prev.end > cur.start:
            prev.end = round(max(prev.start + 0.05, cur.start), 3)
            for w in prev.words:
                w["end"] = min(float(w["end"]), prev.end)
                w["start"] = min(float(w["start"]), max(prev.start, w["end"] - 0.02))

    return chunks_out


def _format_ass_timestamp(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\n", "\\N")
    )


def _pick_ass_fontname() -> str:
    if Path("/usr/share/fonts/truetype/sand-box/google/Barlow/Barlow-Black.ttf").is_file():
        return "Barlow Black"
    if Path("/usr/share/fonts/truetype/sand-box/google/Fira Sans/FiraSans-Black.ttf").is_file():
        return "Fira Sans Black"
    return "DejaVu Sans"


def _render_chunk_with_active_word(lines: list[str], active_word_idx: int) -> str:
    """Format a 1-2 line chunk highlighting the active_word_idx token in warm gold (&H003BD4FF)."""
    rendered_lines: list[str] = []
    word_cursor = 0
    for ln in lines:
        tokens = ln.split()
        parts: list[str] = []
        for tok in tokens:
            esc = _escape_ass_text(tok)
            if word_cursor == active_word_idx:
                parts.append(r"{\c&H0033E0FF&\fscx108\fscy108}" + esc + r"{\r}")
            else:
                parts.append(esc)
            word_cursor += 1
        rendered_lines.append(" ".join(parts))
    return "\\N".join(rendered_lines)


def chunks_to_ass(
    chunks: list[CaptionChunk],
    *,
    width: int = 1080,
    height: int = 1920,
    safe_zone: SafeZone | None = None,
    subtitle_y_ratio: float = 0.643,
    word_highlight: bool = True,
) -> str:
    """Render CaptionChunks into a safe-zone-aware chest-height 9:16 ASS subtitle script."""
    sz = (safe_zone or SafeZone()).scaled(width, height)
    fontname = _pick_ass_fontname()
    base_size = max(42, int(round(76 * (height / 1920.0))))
    punch_size = max(46, int(round(82 * (height / 1920.0))))

    # Dead-center on frame (x=540 on 1080px), chest height y=1235 (strictly above 1248 bottom deadzone)
    pos_x = sz.frame_center_x
    desired_y = int(round(height * subtitle_y_ratio))
    pos_y = min(sz.bottom - max(10, int(round(13 * (height / 1920.0)))), max(sz.top + 220, desired_y))
    margin_v = max(sz.margin_bottom + 12, height - pos_y)

    # Dark navy-black outline (&H001A0F0B) + soft tinted shadow (&H90140A06) instead of muddy gray
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{fontname},{base_size},&H00FFFFFF,&H0033E0FF,&H00120D0B,&H850C0908,"
        f"-1,0,0,0,100,100,0,0,1,6,4,2,{sz.margin_left},{sz.margin_right},{margin_v},1\n"
        f"Style: Punch,{fontname},{punch_size},&H0033E0FF,&H0033E0FF,&H00120D0B,&H850C0908,"
        f"-1,0,0,0,100,100,0,0,1,7,4,2,{sz.margin_left},{sz.margin_right},{margin_v},1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    pos_tag = f"{{\\an2\\pos({pos_x},{pos_y})}}"
    events: list[str] = []
    for ch in chunks:
        # Preserve ALL lines (never silently drop a wrapped line!)
        lines = list(ch.lines) if ch.lines else [ch.text]
        style = "Punch" if ch.emphasis == "punch" else "Default"
        total_line_tokens = sum(len(ln.split()) for ln in lines)

        if word_highlight and ch.words and len(ch.words) == total_line_tokens and style != "Punch":
            chunk_end = max(ch.start + 0.08, ch.end)
            for idx, w in enumerate(ch.words):
                w_start = max(ch.start, float(w["start"]))
                if idx + 1 < len(ch.words):
                    w_end = max(w_start + 0.04, min(chunk_end, float(ch.words[idx + 1]["start"])))
                else:
                    w_end = max(w_start + 0.04, chunk_end)
                if w_end <= w_start:
                    continue
                body = _render_chunk_with_active_word(lines, idx)
                events.append(
                    f"Dialogue: 0,{_format_ass_timestamp(w_start)},{_format_ass_timestamp(w_end)},{style},,0,0,0,,{pos_tag}{body}"
                )
        else:
            start_ts = _format_ass_timestamp(ch.start)
            end_ts = _format_ass_timestamp(max(ch.start + 0.08, ch.end))
            body = "\\N".join(_escape_ass_text(ln) for ln in lines)
            events.append(f"Dialogue: 0,{start_ts},{end_ts},{style},,0,0,0,,{pos_tag}{body}")

    return header + "\n".join(events) + ("\n" if events else "")


def _escape_ffmpeg_filter_path(path: Path) -> str:
    raw = str(path.resolve())
    for ch in ("\\", ":", "'", "[", "]", ",", ";"):
        raw = raw.replace(ch, f"\\{ch}")
    return raw


def _concat_source_segments(
    media_path: Path,
    segments: list[ClipSegment],
    out_concat_mp4: Path,
) -> list[float]:
    """Cut and concatenate raw source video segments at native resolution. Returns known cut times."""
    cmd: list[str] = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for seg in segments:
        dur = max(0.05, seg.end - seg.start)
        cmd.extend(["-ss", f"{seg.start:.3f}", "-t", f"{dur:.3f}", "-i", str(media_path)])

    filter_parts: list[str] = []
    n = len(segments)
    for i in range(n):
        filter_parts.append(f"[{i}:v]setpts=PTS-STARTPTS[v{i}]")
        filter_parts.append(
            f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]"
        )

    if n > 1:
        concat_in = "".join(f"[v{i}][a{i}]" for i in range(n))
        filter_parts.append(f"{concat_in}concat=n={n}:v=1:a=1[vout][aout]")
    else:
        filter_parts.append("[v0]null[vout]")
        filter_parts.append("[a0]anull[aout]")

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(out_concat_mp4),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed for {out_concat_mp4.name}: {proc.stderr.strip()[-600:]}")

    known_cuts: list[float] = []
    acc = 0.0
    for seg in segments[:-1]:
        acc += max(0.05, seg.end - seg.start)
        known_cuts.append(round(acc, 4))
    return known_cuts


def _append_overlay_filters(
    filter_parts: list[str],
    base_label: str,
    overlay_events: list[OverlayEvent],
    first_input_idx: int,
) -> str:
    """Append RGBA PNG overlay compositing with smooth fade-in/fade-out onto base_label."""
    cur_label = base_label
    for idx, ov in enumerate(overlay_events):
        in_idx = first_input_idx + idx
        dur = max(0.10, ov.end - ov.start)
        fi = min(ov.fade_in, dur * 0.35)
        fo = min(ov.fade_out, dur * 0.35)
        fo_start = max(ov.start + fi, ov.end - fo)
        ov_lbl = f"[ov{idx}]"
        out_lbl = f"[vov{idx}]"
        filter_parts.append(
            f"[{in_idx}:v]format=rgba,"
            f"fade=t=in:st={ov.start:.3f}:d={fi:.3f}:alpha=1,"
            f"fade=t=out:st={fo_start:.3f}:d={fo:.3f}:alpha=1{ov_lbl}"
        )
        filter_parts.append(
            f"{cur_label}{ov_lbl}overlay=x={ov.x}:y={ov.y}:"
            f"enable='between(t,{ov.start:.3f},{ov.end:.3f})':shortest=1{out_lbl}"
        )
        cur_label = out_lbl
    return cur_label


def _render_cropped_video_from_concat(
    concat_mp4: Path,
    intervals: list[CropInterval],
    ass_path: Path,
    out_mp4: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    overlay_events: list[OverlayEvent] | None = None,
    encoder_config: Any | None = None,
) -> None:
    """Render a 9:16 MP4 from concatenated source using per-interval editorial crops + overlays + ASS captions."""
    from ..hardware_encode import build_encoder_args, get_best_encoder
    
    escaped_ass = _escape_ffmpeg_filter_path(ass_path)
    overlays = list(overlay_events or [])
    filter_parts: list[str] = []
    
    # Get encoder config
    enc_cfg = encoder_config or get_best_encoder("auto")

    if len(intervals) == 1:
        iv = intervals[0]
        filter_parts.append(
            f"[0:v]crop={iv.crop_w}:{iv.crop_h}:{iv.crop_x}:{iv.crop_y},"
            f"scale={width}:{height}:flags=lanczos,setsar=1,fps=30[vbase]"
        )
    else:
        for i, iv in enumerate(intervals):
            filter_parts.append(
                f"[0:v]trim=start={iv.start:.4f}:end={iv.end:.4f},setpts=PTS-STARTPTS,"
                f"crop={iv.crop_w}:{iv.crop_h}:{iv.crop_x}:{iv.crop_y},"
                f"scale={width}:{height}:flags=lanczos,setsar=1,fps=30[v{i}]"
            )
        concat_in = "".join(f"[v{i}]" for i in range(len(intervals)))
        filter_parts.append(f"{concat_in}concat=n={len(intervals)}:v=1:a=0[vbase]")

    cur_v = _append_overlay_filters(filter_parts, "[vbase]", overlays, first_input_idx=1)
    filter_parts.append(f"{cur_v}ass={escaped_ass}[vout]")

    cmd: list[str] = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(concat_mp4)]
    for ov in overlays:
        cmd.extend(["-loop", "1", "-framerate", "30", "-i", str(ov.image_path)])

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-map",
            "0:a",
        ]
    )
    
    # Add encoder-specific arguments (hardware or software)
    cmd.extend(build_encoder_args(enc_cfg))
    
    cmd.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(out_mp4),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg active-speaker render failed for {out_mp4.name}: {proc.stderr.strip()[-600:]}")


def _render_clip_mp4(
    media_path: Path,
    segments: list[ClipSegment],
    ass_path: Path,
    out_mp4: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    active_speaker: bool = True,
    min_hold_seconds: float = 1.8,
    switch_hysteresis: float = 1.25,
    overlay_events: list[OverlayEvent] | None = None,
    video_encoder: str = "auto",
    crop_mode: str = "active_speaker",
    frame_stride: int = 1,
    detection_scale: float = 0.5,
    temporal_smoothing_frames: int = 3,
) -> tuple[str, ActiveSpeakerPlan | None]:
    """Render a 9:16 MP4 with burned-in safe-zone overlays + ASS captions."""
    if not segments:
        raise ValueError("Cannot render video clip with no segments.")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    has_video = _has_video_stream(media_path)
    escaped_ass = _escape_ffmpeg_filter_path(ass_path)
    overlays = list(overlay_events or [])

    # Get hardware encoder configuration
    encoder_config = get_best_encoder(video_encoder)
    
    if has_video and active_speaker:
        with tempfile.TemporaryDirectory(prefix="podclip_asd_") as tmp_dir:
            concat_mp4 = Path(tmp_dir) / "concat.mp4"
            known_cuts = _concat_source_segments(media_path, segments, concat_mp4)
            crop_plan: ActiveSpeakerPlan | None = None
            try:
                crop_plan = plan_active_speaker_crops(
                    concat_mp4,
                    target_width=width,
                    target_height=height,
                    min_hold_seconds=min_hold_seconds,
                    switch_hysteresis=switch_hysteresis,
                    known_cut_times=known_cuts,
                    frame_stride=frame_stride,
                    detection_scale=detection_scale,
                    temporal_smoothing_frames=temporal_smoothing_frames,
                    crop_mode=crop_mode,  # type: ignore
                )
            except ImportError:
                logger.warning("OpenCV not installed; falling back to center-crop 9:16 rendering.")
            except Exception as exc:
                logger.warning("Active-speaker analysis failed (%s); falling back to center-crop.", exc)

            if crop_plan and crop_plan.crop_intervals:
                _render_cropped_video_from_concat(
                    concat_mp4,
                    crop_plan.crop_intervals,
                    ass_path,
                    out_mp4,
                    width=width,
                    height=height,
                    overlay_events=overlays,
                    encoder_config=encoder_config,
                )
                return "video_9x16_active_speaker", crop_plan

    # Static center-crop video OR audio-only audiogram fallback
    cmd: list[str] = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for seg in segments:
        dur = max(0.05, seg.end - seg.start)
        cmd.extend(["-ss", f"{seg.start:.3f}", "-t", f"{dur:.3f}", "-i", str(media_path)])
    for ov in overlays:
        cmd.extend(["-loop", "1", "-framerate", "30", "-i", str(ov.image_path)])

    filter_parts: list[str] = []
    n = len(segments)

    if has_video:
        for i in range(n):
            filter_parts.append(
                f"[{i}:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},setsar=1,fps=30,setpts=PTS-STARTPTS[v{i}]"
            )
            filter_parts.append(
                f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]"
            )
        if n > 1:
            concat_in = "".join(f"[v{i}][a{i}]" for i in range(n))
            filter_parts.append(f"{concat_in}concat=n={n}:v=1:a=1[vcat][aout]")
            v_src = "[vcat]"
        else:
            v_src = "[v0]"
            filter_parts.append("[a0]anull[aout]")

        cur_v = _append_overlay_filters(filter_parts, v_src, overlays, first_input_idx=n)
        filter_parts.append(f"{cur_v}ass={escaped_ass}[vout]")
        render_kind = "video_9x16"
    else:
        for i in range(n):
            filter_parts.append(
                f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]"
            )
        if n > 1:
            concat_in = "".join(f"[a{i}]" for i in range(n))
            filter_parts.append(f"{concat_in}concat=n={n}:v=0:a=1[acat]")
            a_src = "[acat]"
        else:
            a_src = "[a0]"

        wave_w = int(width * 0.88)
        wave_h = max(160, int(height * 0.16))
        filter_parts.append(f"{a_src}asplit=2[awave][aout]")
        filter_parts.append(f"color=c=0x0f1117:s={width}x{height}:r=30[bg]")
        filter_parts.append(
            f"[awave]showwaves=s={wave_w}x{wave_h}:mode=cline:rate=30:colors=0x7c5cff|0xffffff:scale=sqrt[wave]"
        )
        filter_parts.append(
            "[bg][wave]overlay=x=(W-w)/2:y=(H-h)/2-120:shortest=1[vcomp]"
        )
        cur_v = _append_overlay_filters(filter_parts, "[vcomp]", overlays, first_input_idx=n)
        filter_parts.append(f"{cur_v}ass={escaped_ass}[vout]")
        render_kind = "audiogram_9x16"

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
        ]
    )
    
    # Add encoder-specific arguments (hardware or software)
    cmd.extend(build_encoder_args(encoder_config))
    
    cmd.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(out_mp4),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg render failed for {out_mp4.name}: {proc.stderr.strip()[-600:]}")
    return render_kind, None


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
        max_clips: int = 0,
        render: bool = False,
        active_speaker: bool | None = None,
        transcript_segments: list[Any] | None = None,
        **kwargs: Any,
    ) -> ExportResult:
        src_media: Path | None = None
        if render:
            if media_path is None or not Path(media_path).is_file():
                raise FileNotFoundError(
                    "video_clip --render requires a local source video or audio file (--media)."
                )
            src_media = Path(media_path).resolve()
        elif media_path is not None:
            src_media = Path(media_path)

        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        clips = list(manifest.clips)
        if clip_ids:
            wanted = set(clip_ids)
            clips = [c for c in clips if c.clip_id in wanted]
        elif only_approved:
            clips = [c for c in clips if c.status == "approved"]

        if max_clips and max_clips > 0:
            clips = sorted(clips, key=lambda c: c.score, reverse=True)[:max_clips]

        vc_cfg = config.video_clip
        use_asd = vc_cfg.active_speaker if active_speaker is None else bool(active_speaker)
        cap_cfg = {
            "chunk_words": vc_cfg.chunk_words,
            "max_lines": vc_cfg.max_lines,
            "max_chars_per_line": vc_cfg.max_chars_per_line,
        }

        result = ExportResult(mode=self.name, out_dir=out_root)
        
        # Determine number of render workers
        render_workers = vc_cfg.render_workers
        if render_workers <= 0:
            render_workers = get_optimal_render_workers()
        
        # Prepare export arguments for each clip
        export_args = [
            (manifest, clip, src_media, out_root, vc_cfg, cap_cfg, render, use_asd, transcript_segments)
            for clip in clips
        ]
        
        # Use parallel rendering if enabled and multiple clips
        if render and render_workers > 1 and len(clips) > 1:
            with ThreadPoolExecutor(max_workers=render_workers) as executor:
                futures = {
                    executor.submit(
                        self._export_clip_plan,
                        *args[:6],
                        render=args[6],
                        active_speaker=args[7],
                        transcript_segments=args[8],
                    ): args[1].clip_id
                    for args in export_args
                }
                
                for future in as_completed(futures):
                    clip_id = futures[future]
                    try:
                        clip_info = future.result()
                        result.exported_clips.append(clip_info)
                        result.artifacts.extend(clip_info["artifacts"])
                    except Exception as e:
                        logger.error(f"Failed to export clip {clip_id}: {e}")
        else:
            # Sequential export
            for args in export_args:
                clip_info = self._export_clip_plan(
                    *args[:6],
                    render=args[6],
                    active_speaker=args[7],
                    transcript_segments=args[8],
                )
                result.exported_clips.append(clip_info)
                result.artifacts.extend(clip_info["artifacts"])
        
        return result

    def _export_clip_plan(
        self,
        manifest: ClipManifest,
        clip: ClipCandidate,
        media_path: Path | None,
        out_root: Path,
        vc_cfg: VideoClipConfig,
        cap_cfg: dict[str, Any],
        *,
        render: bool = False,
        active_speaker: bool = True,
        transcript_segments: list[Any] | None = None,
    ) -> dict[str, Any]:
        slug = slugify_id(f"{manifest.source.episode_id}_{clip.clip_id}")
        clip_dir = out_root / slug
        clip_dir.mkdir(parents=True, exist_ok=True)

        segments = _resolve_clip_segments(clip)
        total_dur = sum(max(0.05, s.end - s.start) for s in segments)
        safe_zone = _safe_zone_from_config(vc_cfg)

        chunks = _build_segment_aligned_captions(
            clip,
            segments,
            cap_cfg,
            transcript_segments=transcript_segments,
        )

        # Build Opening Hook Caption + Top Speaker Badge overlays inside StoryPipe safe zone
        overlays_dir = clip_dir / "overlays"
        overlay_events: list[OverlayEvent] = []
        hook_text = ""
        hook_end_time = 0.0

        if getattr(vc_cfg, "show_hook_caption", True):
            hook_text = resolve_hook_caption_text(clip)
            if hook_text:
                hook_dur = min(
                    float(getattr(vc_cfg, "hook_duration_seconds", 3.6)),
                    max(1.5, total_dur * 0.45),
                )
                hook_end_time = round(hook_dur, 3)
                hook_png = overlays_dir / "hook_caption.png"
                hx, hy, hw, hh = render_hook_card_png(hook_text, hook_png, safe_zone)
                overlay_events.append(
                    OverlayEvent(
                        start=0.0,
                        end=hook_end_time,
                        image_path=hook_png,
                        x=hx,
                        y=hy,
                        width=hw,
                        height=hh,
                        kind="hook_caption",
                        fade_in=0.14,
                        fade_out=0.28,
                        label=hook_text,
                    )
                )

        badge_specs = []
        if getattr(vc_cfg, "show_speaker_badge", False):
            badge_start_after = round(hook_end_time + 0.15, 3) if hook_end_time > 0 else 0.0
            badge_specs = build_speaker_badge_specs(
                clip,
                segments,
                manifest.cast_map,
                podcast_mode=str(manifest.metadata.get("podcast_mode", "roleplay")),
                start_after_seconds=badge_start_after,
            )
            png_cache: dict[str, tuple[Path, int, int, int, int]] = {}
            for b_idx, sp in enumerate(badge_specs):
                cache_key = f"{sp.role_label}|{sp.primary_text}|{sp.accent_hex}"
                if cache_key not in png_cache:
                    b_png = overlays_dir / f"badge_{len(png_cache):02d}.png"
                    bx, by, bw, bh = render_speaker_badge_png(
                        sp.role_label, sp.primary_text, sp.accent_hex, b_png, safe_zone, text_hex=sp.text_hex
                    )
                    png_cache[cache_key] = (b_png, bx, by, bw, bh)
                b_png, bx, by, bw, bh = png_cache[cache_key]
                overlay_events.append(
                    OverlayEvent(
                        start=sp.start,
                        end=sp.end,
                        image_path=b_png,
                        x=bx,
                        y=by,
                        width=bw,
                        height=bh,
                        kind="speaker_badge",
                        fade_in=0.16,
                        fade_out=0.22,
                        label=f"{sp.role_label} / {sp.primary_text}".strip(" /"),
                    )
                )

        captions_json_path = clip_dir / "captions.json"
        captions_json_path.write_text(
            json.dumps([asdict(ch) for ch in chunks], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        captions_srt_path = clip_dir / "captions.srt"
        captions_srt_path.write_text(chunks_to_srt(chunks), encoding="utf-8")

        captions_ass_path = clip_dir / "captions.ass"
        captions_ass_path.write_text(
            chunks_to_ass(
                chunks,
                width=vc_cfg.width,
                height=vc_cfg.height,
                safe_zone=safe_zone,
                subtitle_y_ratio=float(getattr(vc_cfg, "subtitle_y_ratio", 0.643)),
                word_highlight=bool(getattr(vc_cfg, "word_highlight", True)),
            ),
            encoding="utf-8",
        )

        visual_cues_data = [
            {
                "start": vc.start,
                "end": vc.end,
                "type": vc.type,
                "intensity": vc.intensity,
                "text": vc.text,
                "query": vc.query,
            }
            for vc in clip.visual_cues
        ]

        ordered_lines = clip.ordered_lines(exclude_ooc=False)
        line_provenance = [
            {
                "line_id": ln.line_id,
                "speaker_id": ln.speaker_id,
                "speaker_name": ln.speaker_name or ln.speaker_id,
                "character": ln.character,
                "role": ln.role,
                "is_cold_open": ln.is_cold_open,
            }
            for ln in ordered_lines
        ]

        planned_mp4_path = clip_dir / f"{slug}.mp4"
        status = "plan_only"
        render_kind = "plan_only"
        crop_plan: ActiveSpeakerPlan | None = None
        if render and media_path is not None:
            render_kind, crop_plan = _render_clip_mp4(
                media_path,
                segments,
                captions_ass_path,
                planned_mp4_path,
                width=vc_cfg.width,
                height=vc_cfg.height,
                active_speaker=active_speaker,
                min_hold_seconds=getattr(vc_cfg, "min_hold_seconds", 1.8),
                switch_hysteresis=getattr(vc_cfg, "switch_hysteresis", 1.25),
                overlay_events=overlay_events,
                video_encoder=getattr(vc_cfg, "video_encoder", "auto"),
                crop_mode=getattr(vc_cfg, "crop_mode", "active_speaker"),
                frame_stride=getattr(vc_cfg, "frame_stride", 1),
                detection_scale=getattr(vc_cfg, "detection_scale", 0.5),
                temporal_smoothing_frames=getattr(vc_cfg, "temporal_smoothing_frames", 3),
            )
            status = "rendered"

        crop_plan_dict = crop_plan.to_dict() if crop_plan is not None else None
        crop_intervals_data = crop_plan_dict["crop_intervals"] if crop_plan_dict else []
        subtitled_word_count = sum(len(ch.text.split()) for ch in chunks)

        plan = {
            "schema_version": "1.2",
            "mode": self.name,
            "status": status,
            "render_kind": render_kind,
            "campaign_id": manifest.campaign_id,
            "podcast_mode": manifest.metadata.get("podcast_mode", "roleplay"),
            "aspect_ratio": vc_cfg.aspect_ratio,
            "resolution": {"width": vc_cfg.width, "height": vc_cfg.height},
            "safe_zone": safe_zone.to_dict(),
            "hook_caption": hook_text,
            "speaker_badges": [sp.to_dict() for sp in badge_specs],
            "overlays": [ov.to_dict() for ov in overlay_events],
            "source_media": str(media_path) if media_path else manifest.source.media_url,
            "planned_output_mp4": str(planned_mp4_path),
            "segments": [asdict(s) for s in segments],
            "has_cold_open": clip.cold_open is not None,
            "active_speaker": crop_plan_dict,
            "crop_intervals": crop_intervals_data,
            "visual_cues": visual_cues_data,
            "cast_map": manifest.cast_map,
            "line_provenance": line_provenance,
            "subtitled_word_count": subtitled_word_count,
            "captions_json": str(captions_json_path),
            "captions_srt": str(captions_srt_path),
            "captions_ass": str(captions_ass_path),
        }
        plan_path = clip_dir / "video_clip_plan.json"
        plan_path.write_text(
            json.dumps(plan, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        metadata = {
            "mode": self.name,
            "status": status,
            "render_kind": render_kind,
            "episode_id": manifest.source.episode_id,
            "campaign_id": manifest.campaign_id,
            "podcast_mode": manifest.metadata.get("podcast_mode", "roleplay"),
            "clip_id": clip.clip_id,
            "title": clip.title,
            "score": clip.score,
            "reason": clip.reason,
            "tags": clip.metadata.get("tags", []),
            "caption_copy": clip.metadata.get("caption_copy", ""),
            "hook_caption": hook_text,
            "safe_zone": safe_zone.to_dict(),
            "speaker_badge_count": len(badge_specs),
            "subtitled_word_count": subtitled_word_count,
            "cast_map": manifest.cast_map,
            "line_provenance": line_provenance,
            "visual_cues": visual_cues_data,
            "crop_interval_count": len(crop_intervals_data),
            "planned_output_mp4": str(planned_mp4_path),
            "captions_srt": str(captions_srt_path),
            "captions_json": str(captions_json_path),
            "captions_ass": str(captions_ass_path),
        }
        meta_path = clip_dir / "metadata.json"
        meta_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        artifacts = [
            str(plan_path),
            str(meta_path),
            str(captions_json_path),
            str(captions_srt_path),
            str(captions_ass_path),
        ]
        if status == "rendered" and planned_mp4_path.is_file():
            artifacts.append(str(planned_mp4_path))

        return {
            "clip_id": clip.clip_id,
            "slug": slug,
            "status": status,
            "render_kind": render_kind,
            "output_mp4": str(planned_mp4_path) if status == "rendered" else None,
            "video_clip_plan_path": str(plan_path),
            "metadata_path": str(meta_path),
            "caption_chunk_count": len(chunks),
            "subtitled_word_count": subtitled_word_count,
            "speaker_badge_count": len(badge_specs),
            "visual_cue_count": len(visual_cues_data),
            "crop_interval_count": len(crop_intervals_data),
            "artifacts": artifacts,
        }
