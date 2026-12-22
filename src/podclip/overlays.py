"""Social-media safe-zone geometry and editorial RGBA overlays (Opening Hook + Top Speaker Tag).

Horizontal centering is strictly dead-center on the frame (x = canvas_width / 2 = 540 on 1080x1920)
with max overlay width <= 680 px (spanning x = 200..880), so every element looks perfectly balanced
while staying strictly clear of StoryPipe's left (0..90) and right action-rail (890..1080) deadzones.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .manifest import ClipCandidate, ClipLine, ClipSegment

# Editorial pill colors: (pill_bg_hex, pill_text_hex)
GM_PILL_COLORS: tuple[str, str] = ("#F4C430", "#141414")
PLAYER_PILL_PALETTE: tuple[tuple[str, str], ...] = (
    ("#FAF9F6", "#141414"),  # Crisp warm-white pill + dark ink
    ("#FF6B6B", "#FFFFFF"),  # Coral pill + crisp white
    ("#38BDF8", "#0F172A"),  # Sky pill + deep navy ink
    ("#34D399", "#0F172A"),  # Emerald pill + deep navy ink
    ("#C084FC", "#0F172A"),  # Violet pill + deep navy ink
)

_GM_ROLE_KEYS = {
    "gamemaster",
    "game master",
    "gm",
    "dm",
    "dungeon master",
    "erzähler",
    "erzaehler",
    "narrator",
    "spielleiter",
}
_GENERIC_SPEAKER_RE = re.compile(r"^SPEAKER_\d+$", re.IGNORECASE)
_HASHTAG_RE = re.compile(r"(?:^|\s)#[A-Za-z0-9_ÄÖÜäöüß]+")
_NON_BMP_RE = re.compile(r"[\U00010000-\U0010ffff]")


@dataclass(frozen=True)
class SafeZone:
    """Editorial safe zone on a vertical canvas (StoryPipe editorial-1 1080x1920 mask)."""

    left: int = 90
    top: int = 280
    right: int = 890
    bottom: int = 1248
    canvas_width: int = 1080
    canvas_height: int = 1920

    @property
    def width(self) -> int:
        return max(100, self.right - self.left)

    @property
    def height(self) -> int:
        return max(100, self.bottom - self.top)

    @property
    def frame_center_x(self) -> int:
        """True visual horizontal center of the frame (540 on 1080px)."""
        return self.canvas_width // 2

    @property
    def center_x(self) -> int:
        """True visual horizontal center of the frame (540 on 1080px)."""
        return self.canvas_width // 2

    @property
    def max_centered_width(self) -> int:
        """Widest element that can be centered on frame_center_x while staying inside [left, right]."""
        half = min(self.frame_center_x - self.left, self.right - self.frame_center_x)
        return max(200, min(680, half * 2 - 20))

    @property
    def margin_left(self) -> int:
        return self.left

    @property
    def margin_right(self) -> int:
        return max(0, self.canvas_width - self.right)

    @property
    def margin_bottom(self) -> int:
        return max(0, self.canvas_height - self.bottom)

    def scaled(self, width: int, height: int) -> "SafeZone":
        if width == self.canvas_width and height == self.canvas_height:
            return self
        sx = width / float(self.canvas_width)
        sy = height / float(self.canvas_height)
        return SafeZone(
            left=int(round(self.left * sx)),
            top=int(round(self.top * sy)),
            right=int(round(self.right * sx)),
            bottom=int(round(self.bottom * sy)),
            canvas_width=width,
            canvas_height=height,
        )

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass
class SpeakerBadgeSpec:
    """Timed top editorial speaker tag event on the rendered clip timeline."""

    start: float
    end: float
    role_label: str      # Shown inside the compact top pill (e.g. "GAME MASTER" or "GUMO DER BARBAR")
    primary_text: str    # Shown floating directly below the pill (e.g. "Jonas Imam" or "Ivan Thieme")
    accent_hex: str      # Pill background hex
    text_hex: str = "#141414"  # Pill text hex
    speaker_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OverlayEvent:
    """A pre-rendered RGBA PNG overlay composited at (x, y) over [start, end]."""

    start: float
    end: float
    image_path: Path
    x: int
    y: int
    width: int
    height: int
    kind: str  # "hook_caption" | "speaker_badge"
    fade_in: float = 0.16
    fade_out: float = 0.24
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "image_path": str(self.image_path),
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "kind": self.kind,
            "fade_in": self.fade_in,
            "fade_out": self.fade_out,
            "label": self.label,
        }


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    if len(cleaned) != 6:
        return (244, 196, 48)
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _load_font(size: int, *, weight: str = "extrabold") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates_by_weight = {
        "black": [
            "/usr/share/fonts/truetype/sand-box/google/Barlow/Barlow-Black.ttf",
            "/usr/share/fonts/truetype/sand-box/google/Fira Sans/FiraSans-Black.ttf",
            "/usr/share/fonts/truetype/sand-box/google/Barlow/Barlow-ExtraBold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "extrabold": [
            "/usr/share/fonts/truetype/sand-box/google/Barlow/Barlow-ExtraBold.ttf",
            "/usr/share/fonts/truetype/sand-box/google/Fira Sans/FiraSans-ExtraBold.ttf",
            "/usr/share/fonts/truetype/sand-box/google/Barlow/Barlow-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "bold": [
            "/usr/share/fonts/truetype/sand-box/google/Barlow/Barlow-Bold.ttf",
            "/usr/share/fonts/truetype/sand-box/google/Fira Sans/FiraSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
    }
    for path in candidates_by_weight.get(weight, candidates_by_weight["bold"]):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_text_pixels(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    *,
    max_lines: int = 2,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), trial, font=font)
        if not cur or (bbox[2] - bbox[0]) <= max_width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    elif cur and len(lines) == max_lines:
        last = lines[-1]
        if not last.endswith("…"):
            lines[-1] = last.rstrip(".,;:!? ") + "…"
    return lines


def _draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    tracking: int = 0,
) -> None:
    if tracking == 0:
        draw.text((x, y), text, font=font, fill=fill)
        return
    cx = x
    for ch in text:
        draw.text((cx, y), ch, font=font, fill=fill)
        bb = draw.textbbox((0, 0), ch, font=font)
        cx += (bb[2] - bb[0]) + tracking


def _measure_tracked_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    tracking: int = 0,
) -> tuple[int, int, int]:
    """Return (width, height, top_offset) for tracked text."""
    if not text:
        return (0, 0, 0)
    full_bb = draw.textbbox((0, 0), text, font=font)
    if tracking == 0:
        return (full_bb[2] - full_bb[0], full_bb[3] - full_bb[1], full_bb[1])
    total_w = 0
    for idx, ch in enumerate(text):
        bb = draw.textbbox((0, 0), ch, font=font)
        total_w += (bb[2] - bb[0])
        if idx + 1 < len(text):
            total_w += tracking
    return (total_w, full_bb[3] - full_bb[1], full_bb[1])


def resolve_hook_caption_text(clip: ClipCandidate) -> str:
    """Resolve a clean, punchy opening hook caption from clip metadata or title."""
    meta = clip.metadata or {}
    raw = str(meta.get("hook_caption") or "").strip()
    if not raw:
        raw = str(meta.get("caption_copy") or "").strip()
    if not raw:
        raw = str(clip.title or "").strip()
    cleaned = _HASHTAG_RE.sub("", raw)
    cleaned = _NON_BMP_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -–—|")
    if len(cleaned) > 74:
        cleaned = cleaned[:71].rsplit(" ", 1)[0].rstrip(".,;:!? ") + "…"
    return cleaned


def _is_generic_placeholder(val: str | None) -> bool:
    s = (val or "").strip()
    return (not s) or bool(_GENERIC_SPEAKER_RE.match(s))


def _resolve_badge_identity(
    line: ClipLine,
    cast_map: dict[str, dict[str, str]],
    *,
    podcast_mode: str = "roleplay",
    pill_assignments: dict[str, tuple[str, str]],
) -> tuple[str, str, str, str, str] | None:
    """Return (speaker_key, pill_label, speaker_name, pill_bg_hex, pill_text_hex) or None."""
    cm = cast_map.get(line.speaker_id) or {}
    speaker_name = (line.speaker_name or cm.get("speaker_name") or "").strip()
    if _is_generic_placeholder(speaker_name):
        speaker_name = ""

    char = (line.character or cm.get("character") or "").strip()
    if _is_generic_placeholder(char) or char.upper() == "OOC":
        char = ""
    if not char and line.role and line.role.upper() != "OOC" and not _is_generic_placeholder(line.role):
        char = line.role.strip()

    if not speaker_name and not char:
        return None

    # Talk mode or identical speaker & character -> single clean pill
    if podcast_mode == "talk" or (speaker_name and (not char or char.lower() == speaker_name.lower())):
        key = speaker_name or char
        bg, fg = pill_assignments.setdefault(
            key, PLAYER_PILL_PALETTE[len(pill_assignments) % len(PLAYER_PILL_PALETTE)]
        )
        return (key, key.upper(), "", bg, fg)

    # Game Master / Narrator role -> warm gold pill "GAME MASTER" + floating white speaker name below
    if char.lower() in _GM_ROLE_KEYS:
        key = f"gm:{speaker_name or char}"
        bg, fg = GM_PILL_COLORS
        return (key, "GAME MASTER", speaker_name, bg, fg)

    # Roleplay player -> crisp pill with character name + floating white player name below
    key = f"pl:{speaker_name}:{char}"
    bg, fg = pill_assignments.setdefault(
        key, PLAYER_PILL_PALETTE[len(pill_assignments) % len(PLAYER_PILL_PALETTE)]
    )
    return (key, char.upper(), speaker_name, bg, fg)


def build_speaker_badge_specs(
    clip: ClipCandidate,
    segments: list[ClipSegment],
    cast_map: dict[str, dict[str, str]] | None = None,
    *,
    podcast_mode: str = "roleplay",
    start_after_seconds: float = 0.0,
    min_badge_duration: float = 1.2,
    merge_gap_seconds: float = 4.0,
) -> list[SpeakerBadgeSpec]:
    """Build calm, merged top editorial speaker-tag intervals aligned to the concatenated clip timeline."""
    cmap = cast_map or {}
    pill_assignments: dict[str, tuple[str, str]] = {}
    raw_specs: list[SpeakerBadgeSpec] = []

    offset = 0.0
    for seg in segments:
        seg_dur = max(0.05, seg.end - seg.start)
        seg_lines = list(clip.cold_open.lines) if (seg.kind == "cold_open" and clip.cold_open) else list(clip.lines)
        for ln in seg_lines:
            ident = _resolve_badge_identity(
                ln,
                cmap,
                podcast_mode=podcast_mode,
                pill_assignments=pill_assignments,
            )
            if ident is None:
                continue
            key, role_label, primary_text, bg_hex, fg_hex = ident
            rel_s = max(0.0, ln.start - seg.start)
            rel_e = min(seg_dur, ln.end - seg.start)
            if rel_e <= rel_s:
                continue
            abs_s = offset + rel_s
            abs_e = offset + rel_e
            if abs_e <= start_after_seconds:
                continue
            abs_s = max(abs_s, start_after_seconds)
            raw_specs.append(
                SpeakerBadgeSpec(
                    start=round(abs_s, 3),
                    end=round(abs_e, 3),
                    role_label=role_label,
                    primary_text=primary_text,
                    accent_hex=bg_hex,
                    text_hex=fg_hex,
                    speaker_key=key,
                )
            )
        offset += seg_dur

    if not raw_specs:
        return []

    raw_specs.sort(key=lambda sp: (sp.start, sp.end))

    merged: list[SpeakerBadgeSpec] = []
    for sp in raw_specs:
        if (
            merged
            and merged[-1].speaker_key == sp.speaker_key
            and (sp.start - merged[-1].end) <= merge_gap_seconds
        ):
            merged[-1].end = max(merged[-1].end, sp.end)
        else:
            if merged and sp.start < merged[-1].end:
                sp.start = merged[-1].end
            if sp.end > sp.start:
                merged.append(sp)

    total_dur = offset
    for i, sp in enumerate(merged):
        next_start = merged[i + 1].start if (i + 1) < len(merged) else total_dur
        hold_target = min(next_start, sp.end + 1.2)
        sp.end = round(max(sp.end, hold_target), 3)

    if len(merged) > 1:
        calm = [sp for sp in merged if (sp.end - sp.start) >= min_badge_duration]
        if calm:
            merged = calm

    return merged


def render_hook_card_png(
    text: str,
    out_path: Path,
    safe_zone: SafeZone,
) -> tuple[int, int, int, int]:
    """Render a native viral TikTok/Reels-style warm-white Opening Hook Banner, dead-center on x=540.

    Returns (x, y, width, height) in target canvas coordinates.
    """
    ss = 2
    scale_y = safe_zone.canvas_height / 1920.0
    max_card_w = min(safe_zone.max_centered_width, int(round(660 * (safe_zone.canvas_width / 1080.0))))
    pad_x = int(round(34 * scale_y))
    pad_y = int(round(18 * scale_y))
    shadow_pad = 22

    font = _load_font(int(round(36 * scale_y)) * ss, weight="extrabold")
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    ddraw = ImageDraw.Draw(dummy)
    text_max_w = (max_card_w - pad_x * 2) * ss
    lines = _wrap_text_pixels(ddraw, text, font, text_max_w, max_lines=2)
    if not lines:
        lines = [text]

    line_bboxes = [ddraw.textbbox((0, 0), ln, font=font) for ln in lines]
    line_heights = [bb[3] - bb[1] for bb in line_bboxes]
    line_widths = [bb[2] - bb[0] for bb in line_bboxes]
    line_gap = int(round(10 * scale_y)) * ss

    content_w = max(line_widths)
    content_h = sum(line_heights) + line_gap * (len(lines) - 1)

    card_w_ss = min(max_card_w * ss, content_w + pad_x * 2 * ss)
    card_h_ss = content_h + pad_y * 2 * ss

    img_w_ss = card_w_ss + shadow_pad * 2 * ss
    img_h_ss = card_h_ss + shadow_pad * 2 * ss
    radius_ss = int(round(22 * scale_y)) * ss
    sp = shadow_pad * ss

    # Soft, clean natural drop shadow
    shadow = Image.new("RGBA", (img_w_ss, img_h_ss), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [sp, sp + 8 * ss, sp + card_w_ss, sp + card_h_ss + 8 * ss],
        radius=radius_ss,
        fill=(10, 14, 24, 125),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=11 * ss))

    canvas = Image.new("RGBA", (img_w_ss, img_h_ss), (0, 0, 0, 0))
    canvas.alpha_composite(shadow)
    draw = ImageDraw.Draw(canvas)

    # Crisp warm-white TikTok/Reels native hook pill (no dark box, no left stripe)
    draw.rounded_rectangle(
        [sp, sp, sp + card_w_ss, sp + card_h_ss],
        radius=radius_ss,
        fill=(252, 251, 248, 250),
    )

    # Centered bold dark text
    ty = sp + pad_y * ss
    for ln, bb, lw, lh in zip(lines, line_bboxes, line_widths, line_heights):
        tx = sp + (card_w_ss - lw) // 2 - bb[0]
        draw.text((tx, ty - bb[1]), ln, font=font, fill=(17, 17, 20, 255))
        ty += lh + line_gap

    out_w = max(1, img_w_ss // ss)
    out_h = max(1, img_h_ss // ss)
    final_img = canvas.resize((out_w, out_h), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(out_path, format="PNG")

    # Dead-center on x = 540, cleanly above speaker's hair in close-up (y ~ 215..330)
    x = safe_zone.frame_center_x - out_w // 2
    y = int(round(182 * scale_y)) - shadow_pad
    return (x, y, out_w, out_h)


def render_speaker_badge_png(
    role_label: str,
    primary_text: str,
    accent_hex: str,
    out_path: Path,
    safe_zone: SafeZone,
    *,
    text_hex: str = "#141414",
) -> tuple[int, int, int, int]:
    """Render a symmetrical Two-Tier Editorial Speaker Tag dead-center on x=540.

    Tier 1: Compact rounded pill with bold uppercase character/role.
    Tier 2: Floating bold white speaker name directly beneath (NO box around it),
            with crisp dark outline + soft drop shadow for legibility over bright lamps.

    Returns (x, y, width, height) in target canvas coordinates.
    """
    ss = 2
    scale_y = safe_zone.canvas_height / 1920.0
    max_total_w = min(safe_zone.max_centered_width, int(round(640 * (safe_zone.canvas_width / 1080.0))))
    pill_pad_x = int(round(26 * scale_y))
    pill_pad_y = int(round(10 * scale_y))
    tier_gap = int(round(10 * scale_y))
    shadow_pad = 20

    pill_font = _load_font(int(round(23 * scale_y)) * ss, weight="black")
    name_font = _load_font(int(round(36 * scale_y)) * ss, weight="extrabold")
    tracking_ss = int(round(2 * scale_y)) * ss

    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    ddraw = ImageDraw.Draw(dummy)

    pill_text = role_label.strip()
    name_text = primary_text.strip()

    pw, ph, p_top = _measure_tracked_text(ddraw, pill_text, pill_font, tracking=tracking_ss) if pill_text else (0, 0, 0)
    name_bb = ddraw.textbbox((0, 0), name_text, font=name_font) if name_text else (0, 0, 0, 0)
    nw = name_bb[2] - name_bb[0]
    nh = name_bb[3] - name_bb[1]

    pill_w_ss = min(max_total_w * ss, pw + pill_pad_x * 2 * ss) if pill_text else 0
    pill_h_ss = (ph + pill_pad_y * 2 * ss) if pill_text else 0

    content_w_ss = min(max_total_w * ss, max(pill_w_ss, nw + 24 * ss))
    content_h_ss = pill_h_ss + (tier_gap * ss + nh if (pill_text and name_text) else nh)

    img_w_ss = content_w_ss + shadow_pad * 2 * ss
    img_h_ss = content_h_ss + shadow_pad * 2 * ss
    sp = shadow_pad * ss

    canvas = Image.new("RGBA", (img_w_ss, img_h_ss), (0, 0, 0, 0))

    # Tier 1: Symmetrical rounded pill
    if pill_text:
        pill_x0 = (img_w_ss - pill_w_ss) // 2
        pill_y0 = sp
        pill_x1 = pill_x0 + pill_w_ss
        pill_y1 = pill_y0 + pill_h_ss
        radius_ss = pill_h_ss // 2

        p_shadow = Image.new("RGBA", (img_w_ss, img_h_ss), (0, 0, 0, 0))
        ps_draw = ImageDraw.Draw(p_shadow)
        ps_draw.rounded_rectangle(
            [pill_x0, pill_y0 + 5 * ss, pill_x1, pill_y1 + 5 * ss],
            radius=radius_ss,
            fill=(8, 12, 22, 130),
        )
        p_shadow = p_shadow.filter(ImageFilter.GaussianBlur(radius=7 * ss))
        canvas.alpha_composite(p_shadow)

        p_draw = ImageDraw.Draw(canvas)
        br, bg, bb = _hex_to_rgb(accent_hex)
        fr, fg, fb = _hex_to_rgb(text_hex)
        p_draw.rounded_rectangle(
            [pill_x0, pill_y0, pill_x1, pill_y1],
            radius=radius_ss,
            fill=(br, bg, bb, 248),
        )
        ptx = pill_x0 + (pill_w_ss - pw) // 2
        pty = pill_y0 + (pill_h_ss - ph) // 2 - p_top
        _draw_tracked_text(p_draw, ptx, pty, pill_text, pill_font, (fr, fg, fb, 255), tracking=tracking_ss)

    # Tier 2: Floating bold white speaker name directly beneath (NO box!)
    if name_text:
        nx = (img_w_ss - nw) // 2 - name_bb[0]
        ny = sp + (pill_h_ss + tier_gap * ss if pill_text else 0) - name_bb[1]

        # Soft dark drop shadow layer for legibility even over bright studio bulbs
        t_shadow = Image.new("RGBA", (img_w_ss, img_h_ss), (0, 0, 0, 0))
        ts_draw = ImageDraw.Draw(t_shadow)
        ts_draw.text(
            (nx, ny + 4 * ss),
            name_text,
            font=name_font,
            fill=(8, 12, 22, 220),
            stroke_width=max(2, 3 * ss),
            stroke_fill=(8, 12, 22, 220),
        )
        t_shadow = t_shadow.filter(ImageFilter.GaussianBlur(radius=5 * ss))
        canvas.alpha_composite(t_shadow)

        # Crisp white foreground with subtle dark edge stroke
        n_draw = ImageDraw.Draw(canvas)
        n_draw.text(
            (nx, ny),
            name_text,
            font=name_font,
            fill=(255, 255, 255, 255),
            stroke_width=max(1, int(1.6 * ss)),
            stroke_fill=(10, 14, 24, 200),
        )

    out_w = max(1, img_w_ss // ss)
    out_h = max(1, img_h_ss // ss)
    final_img = canvas.resize((out_w, out_h), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(out_path, format="PNG")

    # Dead-center on x = 540, cleanly above hair in both wide & close-up shots (y ~ 242..338)
    x = safe_zone.frame_center_x - out_w // 2
    y = int(round(206 * scale_y)) - shadow_pad
    return (x, y, out_w, out_h)
