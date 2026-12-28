"""Configuration loader (YAML + environment variables) with campaign & podcast_mode support."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

DEFAULT_LLM_BASE_URL = "https://ollama.com/v1"
DEFAULT_LLM_MODEL = "glm-5.3-flash"

# Standard StoryPipe v3 performance/expression vocabulary (used across production plans)
DEFAULT_STORYPIPE_PERFORMANCES: tuple[str, ...] = (
    "neutral",
    "angry",
    "deadpan",
    "disbelief",
    "fake_empathy",
    "fascinated",
    "glee",
    "manic",
    "sad",
    "shock",
    "skeptical",
    "smug",
    "worried",
)

PodcastMode = Literal["roleplay", "talk"]
TranscriptSource = Literal["auto", "whisper", "youtube"]
CropMode = Literal["active_speaker", "center", "left", "right", "custom"]
VideoEncoder = Literal["auto", "videotoolbox", "libx264"]


@dataclass
class FastModeConfig:
    """Configuration for high-throughput fast-path processing."""
    # YouTube transcript fast-path
    transcript_source: TranscriptSource = "auto"
    youtube_subtitle_language: str = "de"
    prefer_manual_subtitles: bool = True
    whisper_clips_only: bool = True  # Run Whisper only on selected clips
    
    # Clip-only video downloads
    section_download: bool = True  # Use yt-dlp --download-sections
    section_padding_seconds: float = 3.0  # Padding around clip sections
    section_download_fallback: bool = True  # Fall back to full download on failure
    
    # Parallel processing
    llm_concurrency: int = 1  # Number of parallel LLM chunk requests (api mode only)
    discovery_workers: int = 3  # Parallel transcript/LLM discovery workers
    download_workers: int = 2  # Parallel video download workers (conservative for rate limits)
    render_workers: int = 0  # Parallel clip render workers (0 = auto-detect)


@dataclass
class CropConfig:
    """Configuration for video cropping/framing modes."""
    mode: CropMode = "active_speaker"
    # Custom crop ROI (normalized 0-1 coordinates)
    custom_x: float = 0.5  # Center X
    custom_y: float = 0.5  # Center Y
    custom_width: float = 1.0  # Width ratio
    # Active speaker optimizations
    frame_stride: int = 1  # Sample every Nth frame (1 = all frames)
    detection_scale: float = 0.5  # Downscale factor for face detection
    temporal_smoothing_frames: int = 3  # Frames to smooth crop transitions


@dataclass
class CampaignConfig:
    campaign_id: str
    name: str = ""
    mode: PodcastMode | None = None  # optional per-campaign override: "roleplay" | "talk"
    cast: dict[str, str] = field(default_factory=dict)  # real speaker_id -> character_name
    extra_roles: list[str] = field(default_factory=lambda: ["Erzähler", "OOC"])


VALID_LLM_MODES = {"api", "agent", "cli"}
VALID_STORYPIPE_MODES = {"cartoon", "splitscreen"}


@dataclass
class LLMConfig:
    mode: str = "api"  # api | agent | cli
    base_url: str = DEFAULT_LLM_BASE_URL
    api_key: str = ""
    model: str = DEFAULT_LLM_MODEL
    cli_command: str = ""
    cli_timeout_seconds: int = 180
    agent_dir: str = ""
    chunk_max_chars: int = 9000
    chunk_overlap_segments: int = 6
    temperature: float = 0.2
    timeout_seconds: float = 180.0
    reasoning_effort: str | None = "low"


@dataclass
class TranscribeConfig:
    backend: str = "auto"  # auto | mlx | faster-whisper | mock
    model: str = "large-v3-turbo"
    language: str = "de"


@dataclass
class PrefilterConfig:
    enabled: bool = True
    window_seconds: float = 20.0
    step_seconds: float = 5.0
    min_score: float = 0.55


@dataclass
class VoicesConfig:
    db_dir: str = "voices"
    similarity_threshold: float = 0.78
    unknown_sample_seconds: float = 8.0


@dataclass
class StoryPipeConfig:
    mode: str = "cartoon"  # cartoon | splitscreen (StoryPipe 0.9.0 production mode)
    sample_rate: int = 48000
    default_background: str = "tavern_main"
    default_camera: str = "medium"
    exclude_ooc: bool = True
    series_repo: str = ""
    role_rigs: dict[str, dict[str, str]] = field(default_factory=dict)
    known_backgrounds: list[str] = field(default_factory=list)
    known_props: list[str] = field(default_factory=list)
    known_rigs: list[str] = field(default_factory=list)
    character_notes: dict[str, dict[str, Any]] = field(default_factory=dict)
    allowed_performances: list[str] = field(
        default_factory=lambda: list(DEFAULT_STORYPIPE_PERFORMANCES)
    )
    scene_context_enabled: bool = True
    scene_context_top_n: int = 5
    scene_context_lookback_seconds: float = 300.0
    scene_context_lookahead_seconds: float = 30.0


@dataclass
class VideoClipConfig:
    aspect_ratio: str = "9:16"
    width: int = 1080
    height: int = 1920
    chunk_words: tuple[int, int] = (2, 3)
    max_lines: int = 2
    max_chars_per_line: int = 20
    active_speaker: bool = True
    min_hold_seconds: float = 1.8
    switch_hysteresis: float = 1.25
    word_highlight: bool = True
    subtitle_y_ratio: float = 0.643
    show_speaker_badge: bool = False
    show_hook_caption: bool = True
    hook_duration_seconds: float = 3.6
    safe_zone_left: int = 90
    safe_zone_top: int = 280
    safe_zone_right: int = 890
    safe_zone_bottom: int = 1248
    # Hardware encoding (auto detects h264_videotoolbox on Apple Silicon)
    video_encoder: VideoEncoder = "auto"
    # Parallel clip rendering (0 = auto-detect based on CPU cores)
    render_workers: int = 0
    # Crop/framing mode (active_speaker, center, left, right, custom)
    crop_mode: CropMode = "active_speaker"
    crop_custom_x: float = 0.5  # Normalized center X for custom crop
    crop_custom_y: float = 0.5  # Normalized center Y for custom crop
    crop_custom_width: float = 1.0  # Width ratio for custom crop
    # Active speaker optimization settings
    frame_stride: int = 1  # Sample every Nth frame (1=all, 5-10 for speed)
    detection_scale: float = 0.5  # Downscale factor for face detection
    temporal_smoothing_frames: int = 3  # Smooth crop transitions


@dataclass
class SheetsConfig:
    sheet_id: str = ""
    service_account_json: str = ""
    clips_worksheet: str = "Clips"
    speakers_worksheet: str = "UnknownSpeakers"


@dataclass
class PodclipConfig:
    podcast_name: str = ""
    podcast_mode: PodcastMode = "roleplay"  # "roleplay" (DnD/RPG) | "talk" (normal podcasts)
    rss_url: str = ""
    language: str = "de"
    campaign_id: str = ""
    campaigns: dict[str, CampaignConfig] = field(default_factory=dict)
    cast_overrides: dict[str, str] = field(default_factory=dict)  # per-episode speaker_id -> character
    known_roles: list[str] = field(
        default_factory=lambda: ["Erzähler", "OOC"]
    )
    cache_dir: str = ""
    webhook_url: str = ""
    llm: LLMConfig = field(default_factory=LLMConfig)
    transcribe: TranscribeConfig = field(default_factory=TranscribeConfig)
    prefilter: PrefilterConfig = field(default_factory=PrefilterConfig)
    voices: VoicesConfig = field(default_factory=VoicesConfig)
    storypipe: StoryPipeConfig = field(default_factory=StoryPipeConfig)
    video_clip: VideoClipConfig = field(default_factory=VideoClipConfig)
    sheets: SheetsConfig = field(default_factory=SheetsConfig)
    fast_mode: FastModeConfig = field(default_factory=FastModeConfig)
    crop: CropConfig = field(default_factory=CropConfig)

    def resolve_campaign(
        self,
        campaign_id: str | None = None,
        cast_overrides: dict[str, str] | None = None,
    ) -> tuple[str | None, PodcastMode, dict[str, str], list[str]]:
        """Resolve effective (campaign_id, podcast_mode, campaign_cast_map, known_roles)."""
        eff_cid = (campaign_id if campaign_id is not None else self.campaign_id) or None
        camp = self.campaigns.get(eff_cid) if eff_cid else None

        eff_mode: PodcastMode = (camp.mode if camp and camp.mode else self.podcast_mode)
        merged_cast: dict[str, str] = {}
        if camp:
            merged_cast.update(camp.cast)
        if self.cast_overrides:
            merged_cast.update(self.cast_overrides)
        if cast_overrides:
            merged_cast.update(cast_overrides)

        roles: list[str] = []
        if eff_mode == "roleplay":
            for ch in merged_cast.values():
                if ch and ch not in roles:
                    roles.append(ch)
            extra = camp.extra_roles if camp else self.known_roles
            for r in extra:
                if r and r not in roles:
                    roles.append(r)
            if not roles:
                roles = list(self.known_roles)

        return eff_cid, eff_mode, merged_cast, roles


def parse_cast_overrides(items: list[str] | None) -> dict[str, str]:
    """Parse repeatable CLI --cast-override speaker_id=Character pairs."""
    out: dict[str, str] = {}
    for raw in items or []:
        if "=" not in raw:
            raise ValueError(f"Invalid --cast-override {raw!r}. Expected format: speaker_id=Character")
        k, v = raw.split("=", 1)
        key, val = k.strip(), v.strip()
        if not key or not val:
            raise ValueError(f"Invalid --cast-override {raw!r}. Both speaker_id and Character must be non-empty.")
        out[key] = val
    return out


def load_config(path: str | Path | None = None) -> PodclipConfig:
    """Load configuration from optional YAML file and override with environment variables."""
    raw: dict[str, Any] = {}
    if path is not None:
        cfg_path = Path(path)
        if cfg_path.is_file():
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    cfg = PodclipConfig()
    pod = raw.get("podcast") or {}
    cfg.podcast_name = pod.get("name", cfg.podcast_name)
    raw_mode = (os.getenv("PODCLIP_PODCAST_MODE") or pod.get("mode") or cfg.podcast_mode).strip().lower()
    cfg.podcast_mode = "talk" if raw_mode == "talk" else "roleplay"
    cfg.rss_url = pod.get("rss_url", cfg.rss_url)
    cfg.language = os.getenv("PODCLIP_LANGUAGE") or pod.get("language", cfg.language)
    cfg.campaign_id = os.getenv("PODCLIP_CAMPAIGN_ID") or pod.get("campaign_id") or raw.get("campaign_id") or ""
    if pod.get("known_roles"):
        cfg.known_roles = list(pod["known_roles"])

    raw_campaigns = raw.get("campaigns") or pod.get("campaigns") or {}
    for cid, cdata in raw_campaigns.items():
        cdata = cdata or {}
        cmode_raw = cdata.get("mode")
        cmode: PodcastMode | None = None
        if cmode_raw:
            cmode = "talk" if str(cmode_raw).strip().lower() == "talk" else "roleplay"
        cfg.campaigns[str(cid)] = CampaignConfig(
            campaign_id=str(cid),
            name=str(cdata.get("name") or cid),
            mode=cmode,
            cast={str(k): str(v) for k, v in (cdata.get("cast") or {}).items()},
            extra_roles=list(cdata.get("extra_roles") or ["Erzähler", "OOC"]),
        )

    llm_raw = raw.get("llm") or {}
    raw_llm_mode = (os.getenv("PODCLIP_LLM_MODE") or llm_raw.get("mode") or "api").strip().lower()
    if raw_llm_mode not in VALID_LLM_MODES:
        raise ValueError(f"Invalid LLM mode {raw_llm_mode!r}. Expected one of: {', '.join(sorted(VALID_LLM_MODES))}")
    cfg.llm = LLMConfig(
        mode=raw_llm_mode,
        base_url=os.getenv("LLM_BASE_URL") or llm_raw.get("base_url") or DEFAULT_LLM_BASE_URL,
        api_key=os.getenv("LLM_API_KEY") or llm_raw.get("api_key") or "",
        model=os.getenv("LLM_MODEL") or llm_raw.get("model") or DEFAULT_LLM_MODEL,
        cli_command=os.getenv("PODCLIP_LLM_CLI_CMD") or llm_raw.get("cli_command") or "",
        cli_timeout_seconds=int(os.getenv("PODCLIP_LLM_CLI_TIMEOUT") or llm_raw.get("cli_timeout_seconds", 180)),
        agent_dir=os.getenv("PODCLIP_AGENT_DIR") or llm_raw.get("agent_dir") or "",
        chunk_max_chars=int(llm_raw.get("chunk_max_chars", 9000)),
        chunk_overlap_segments=int(llm_raw.get("chunk_overlap_segments", 6)),
        temperature=float(llm_raw.get("temperature", 0.2)),
        timeout_seconds=float(llm_raw.get("timeout_seconds", 180.0)),
        reasoning_effort=(
            None
            if (os.getenv("LLM_REASONING_EFFORT", str(llm_raw.get("reasoning_effort", "low"))).strip().lower() in {"", "none", "off"})
            else os.getenv("LLM_REASONING_EFFORT", str(llm_raw.get("reasoning_effort", "low"))).strip()
        ),
    )

    tr_raw = raw.get("transcribe") or {}
    cfg.transcribe = TranscribeConfig(
        backend=os.getenv("PODCLIP_TRANSCRIBE_BACKEND") or tr_raw.get("backend") or "auto",
        model=os.getenv("PODCLIP_WHISPER_MODEL") or tr_raw.get("model") or "large-v3-turbo",
        language=os.getenv("PODCLIP_LANGUAGE") or tr_raw.get("language") or cfg.language,
    )

    pf_raw = raw.get("prefilter") or {}
    cfg.prefilter = PrefilterConfig(
        enabled=bool(pf_raw.get("enabled", True)),
        window_seconds=float(pf_raw.get("window_seconds", 20.0)),
        step_seconds=float(pf_raw.get("step_seconds", 5.0)),
        min_score=float(pf_raw.get("min_score", 0.55)),
    )

    v_raw = raw.get("voices") or {}
    cfg.voices = VoicesConfig(
        db_dir=v_raw.get("db_dir", "voices"),
        similarity_threshold=float(v_raw.get("similarity_threshold", 0.78)),
        unknown_sample_seconds=float(v_raw.get("unknown_sample_seconds", 8.0)),
    )

    sp_raw = raw.get("storypipe") or {}
    env_series_repo = os.getenv("PODCLIP_SERIES_REPO") or ""
    env_sp_mode = (os.getenv("PODCLIP_STORYPIPE_MODE") or "").strip().lower()
    if sp_raw:
        raw_sp_mode = (env_sp_mode or str(sp_raw.get("mode") or cfg.storypipe.mode)).strip().lower()
        if raw_sp_mode not in VALID_STORYPIPE_MODES:
            raise ValueError(
                f"Invalid storypipe mode {raw_sp_mode!r}. Expected one of: {', '.join(sorted(VALID_STORYPIPE_MODES))}"
            )
        cfg.storypipe.mode = raw_sp_mode
        cfg.storypipe.series_repo = str(sp_raw.get("series_repo") or "")
        cfg.storypipe.sample_rate = int(sp_raw.get("sample_rate", cfg.storypipe.sample_rate))
        cfg.storypipe.default_background = sp_raw.get("default_background", cfg.storypipe.default_background)
        cfg.storypipe.default_camera = sp_raw.get("default_camera", cfg.storypipe.default_camera)
        cfg.storypipe.exclude_ooc = bool(sp_raw.get("exclude_ooc", cfg.storypipe.exclude_ooc))
        if sp_raw.get("role_rigs"):
            cfg.storypipe.role_rigs = dict(sp_raw["role_rigs"])
        if sp_raw.get("known_backgrounds"):
            cfg.storypipe.known_backgrounds = [str(x) for x in sp_raw["known_backgrounds"]]
        if sp_raw.get("known_props"):
            cfg.storypipe.known_props = [str(x) for x in sp_raw["known_props"]]
        if sp_raw.get("known_rigs"):
            cfg.storypipe.known_rigs = [str(x) for x in sp_raw["known_rigs"]]
        if sp_raw.get("character_notes") and isinstance(sp_raw["character_notes"], dict):
            cfg.storypipe.character_notes = dict(sp_raw["character_notes"])
        if sp_raw.get("allowed_performances"):
            cfg.storypipe.allowed_performances = [str(x) for x in sp_raw["allowed_performances"]]
        if "scene_context_enabled" in sp_raw:
            cfg.storypipe.scene_context_enabled = bool(sp_raw["scene_context_enabled"])
        if "scene_context_top_n" in sp_raw:
            cfg.storypipe.scene_context_top_n = int(sp_raw["scene_context_top_n"])
        if "scene_context_lookback_seconds" in sp_raw:
            cfg.storypipe.scene_context_lookback_seconds = float(sp_raw["scene_context_lookback_seconds"])
        if "scene_context_lookahead_seconds" in sp_raw:
            cfg.storypipe.scene_context_lookahead_seconds = float(sp_raw["scene_context_lookahead_seconds"])

    vc_raw = raw.get("video_clip") or {}
    if vc_raw:
        cw = vc_raw.get("chunk_words", [2, 3])
        raw_encoder = str(vc_raw.get("video_encoder", "auto")).strip().lower()
        video_encoder: VideoEncoder = raw_encoder if raw_encoder in {"auto", "videotoolbox", "libx264"} else "auto"
        raw_crop_mode = str(vc_raw.get("crop_mode", "active_speaker")).strip().lower()
        crop_mode: CropMode = raw_crop_mode if raw_crop_mode in {"active_speaker", "center", "left", "right", "custom"} else "active_speaker"
        cfg.video_clip = VideoClipConfig(
            aspect_ratio=vc_raw.get("aspect_ratio", "9:16"),
            width=int(vc_raw.get("width", 1080)),
            height=int(vc_raw.get("height", 1920)),
            chunk_words=(int(cw[0]), int(cw[1])),
            max_lines=int(vc_raw.get("max_lines", 2)),
            max_chars_per_line=int(vc_raw.get("max_chars_per_line", 20)),
            active_speaker=bool(vc_raw.get("active_speaker", True)),
            min_hold_seconds=float(vc_raw.get("min_hold_seconds", 1.8)),
            switch_hysteresis=float(vc_raw.get("switch_hysteresis", 1.25)),
            word_highlight=bool(vc_raw.get("word_highlight", True)),
            subtitle_y_ratio=float(vc_raw.get("subtitle_y_ratio", 0.643)),
            show_speaker_badge=bool(vc_raw.get("show_speaker_badge", False)),
            show_hook_caption=bool(vc_raw.get("show_hook_caption", True)),
            hook_duration_seconds=float(vc_raw.get("hook_duration_seconds", 3.6)),
            safe_zone_left=int(vc_raw.get("safe_zone_left", 90)),
            safe_zone_top=int(vc_raw.get("safe_zone_top", 280)),
            safe_zone_right=int(vc_raw.get("safe_zone_right", 890)),
            safe_zone_bottom=int(vc_raw.get("safe_zone_bottom", 1248)),
            video_encoder=video_encoder,
            render_workers=int(vc_raw.get("render_workers", 0)),
            crop_mode=crop_mode,
            crop_custom_x=float(vc_raw.get("crop_custom_x", 0.5)),
            crop_custom_y=float(vc_raw.get("crop_custom_y", 0.5)),
            crop_custom_width=float(vc_raw.get("crop_custom_width", 1.0)),
            frame_stride=int(vc_raw.get("frame_stride", 1)),
            detection_scale=float(vc_raw.get("detection_scale", 0.5)),
            temporal_smoothing_frames=int(vc_raw.get("temporal_smoothing_frames", 3)),
        )

    # Load fast_mode config
    fm_raw = raw.get("fast_mode") or {}
    if fm_raw:
        raw_ts = str(fm_raw.get("transcript_source", "auto")).strip().lower()
        transcript_source: TranscriptSource = raw_ts if raw_ts in {"auto", "whisper", "youtube"} else "auto"
        cfg.fast_mode = FastModeConfig(
            transcript_source=transcript_source,
            youtube_subtitle_language=str(fm_raw.get("youtube_subtitle_language", cfg.language)),
            prefer_manual_subtitles=bool(fm_raw.get("prefer_manual_subtitles", True)),
            whisper_clips_only=bool(fm_raw.get("whisper_clips_only", True)),
            section_download=bool(fm_raw.get("section_download", True)),
            section_padding_seconds=float(fm_raw.get("section_padding_seconds", 3.0)),
            section_download_fallback=bool(fm_raw.get("section_download_fallback", True)),
            llm_concurrency=int(fm_raw.get("llm_concurrency", 1)),
            discovery_workers=int(fm_raw.get("discovery_workers", 3)),
            download_workers=int(fm_raw.get("download_workers", 2)),
            render_workers=int(fm_raw.get("render_workers", 0)),
        )
    
    # Load crop config
    crop_raw = raw.get("crop") or {}
    if crop_raw:
        raw_crop_mode = str(crop_raw.get("mode", "active_speaker")).strip().lower()
        crop_mode_val: CropMode = raw_crop_mode if raw_crop_mode in {"active_speaker", "center", "left", "right", "custom"} else "active_speaker"
        cfg.crop = CropConfig(
            mode=crop_mode_val,
            custom_x=float(crop_raw.get("custom_x", 0.5)),
            custom_y=float(crop_raw.get("custom_y", 0.5)),
            custom_width=float(crop_raw.get("custom_width", 1.0)),
            frame_stride=int(crop_raw.get("frame_stride", 1)),
            detection_scale=float(crop_raw.get("detection_scale", 0.5)),
            temporal_smoothing_frames=int(crop_raw.get("temporal_smoothing_frames", 3)),
        )

    sh_raw = raw.get("sheets") or {}
    cfg.sheets = SheetsConfig(
        sheet_id=os.getenv("GOOGLE_SHEET_ID") or sh_raw.get("sheet_id") or "",
        service_account_json=os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON") or sh_raw.get("service_account_json") or "",
        clips_worksheet=sh_raw.get("clips_worksheet", "Clips"),
        speakers_worksheet=sh_raw.get("speakers_worksheet", "UnknownSpeakers"),
    )

    wh_raw = raw.get("webhook") or {}
    cfg.webhook_url = os.getenv("WEBHOOK_URL") or wh_raw.get("url") or ""
    if env_sp_mode:
        if env_sp_mode not in VALID_STORYPIPE_MODES:
            raise ValueError(
                f"Invalid PODCLIP_STORYPIPE_MODE {env_sp_mode!r}. Expected one of: {', '.join(sorted(VALID_STORYPIPE_MODES))}"
            )
        cfg.storypipe.mode = env_sp_mode
    if env_series_repo:
        cfg.storypipe.series_repo = env_series_repo
    if cfg.storypipe.series_repo:
        from .series_repo import apply_series_repo
        apply_series_repo(cfg)

    cfg.cache_dir = os.getenv("PODCLIP_CACHE_DIR") or raw.get("cache_dir") or ""
    return cfg
