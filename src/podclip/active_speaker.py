"""Active-Speaker Detection (ASD) & Editorial 9:16 Reframing for multi-person podcast videos.

Pipeline:
1. Frame-accurate hard scene-cut detection (spatial L1 diff + HSV histogram correlation + known segment cuts).
2. Per-scene face detection (OpenCV FaceDetectorYN / YuNet, with Haar fallback) & face tracking.
3. Active speaker lip-motion scoring:
   - Primary: MediaPipe FaceLandmarker on padded face crops (inner-lip MAR + jawOpen temporal delta).
   - Secondary/fallback: Illumination-normalized Mouth-ROI vs upper-face differential motion.
   - Weighted by local audio RMS speech activity so silent movement does not steal focus.
4. Editorial 9:16 shot planner with minimum hold duration, switch hysteresis, and locked median-cx framing
   (clean multi-cam hard cuts, zero seasick panning).

Fast mode optimizations:
- Crop presets (center, left, right, custom) to skip face detection entirely
- Frame striding to sample every Nth frame for faster detection
- Downscaled detection frames for faster processing
- Temporal smoothing to reduce jitter
"""
from __future__ import annotations

import logging
import os
import statistics
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

CropMode = Literal["active_speaker", "center", "left", "right", "custom"]

logger = logging.getLogger(__name__)

YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

FACE_LANDMARKER_NAME = "face_landmarker.task"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


@dataclass
class CropInterval:
    """One editorial 9:16 crop shot within the concatenated clip timeline."""

    start: float
    end: float
    crop_x: int
    crop_y: int
    crop_w: int
    crop_h: int
    track_id: int | None = None
    faces_in_scene: int = 0
    reason: str = "initial"  # initial | scene_cut | speaker_switch | fallback_center
    speaker_score: float = 0.0


@dataclass
class ActiveSpeakerPlan:
    """Full active-speaker reframing plan for a clip video."""

    source_width: int
    source_height: int
    duration: float
    crop_width: int
    crop_height: int
    scene_cuts: list[float] = field(default_factory=list)
    crop_intervals: list[CropInterval] = field(default_factory=list)
    detector_backend: str = "yunet"
    lip_backend: str = "mediapipe+roi"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_width": self.source_width,
            "source_height": self.source_height,
            "duration": round(self.duration, 3),
            "crop_width": self.crop_width,
            "crop_height": self.crop_height,
            "detector_backend": self.detector_backend,
            "lip_backend": self.lip_backend,
            "scene_cuts": [round(t, 3) for t in self.scene_cuts],
            "crop_intervals": [
                {
                    "start": round(iv.start, 3),
                    "end": round(iv.end, 3),
                    "crop_x": iv.crop_x,
                    "crop_y": iv.crop_y,
                    "crop_w": iv.crop_w,
                    "crop_h": iv.crop_h,
                    "track_id": iv.track_id,
                    "faces_in_scene": iv.faces_in_scene,
                    "reason": iv.reason,
                    "speaker_score": round(iv.speaker_score, 4),
                }
                for iv in self.crop_intervals
            ],
        }


@dataclass
class TrackSample:
    """One sampled observation of a tracked face inside a scene."""

    time: float
    cx: float
    cy: float
    w: float
    h: float
    activity: float = 0.0


@dataclass
class SceneTrack:
    """A single person tracked across frames within one camera scene."""

    track_id: int
    samples: list[TrackSample] = field(default_factory=list)

    @property
    def median_cx(self) -> float:
        return float(statistics.median(s.cx for s in self.samples)) if self.samples else 0.0

    @property
    def median_cy(self) -> float:
        return float(statistics.median(s.cy for s in self.samples)) if self.samples else 0.0

    @property
    def median_w(self) -> float:
        return float(statistics.median(s.w for s in self.samples)) if self.samples else 0.0

    @property
    def median_h(self) -> float:
        return float(statistics.median(s.h for s in self.samples)) if self.samples else 0.0


def compute_crop_dimensions(
    source_width: int,
    source_height: int,
    target_width: int = 1080,
    target_height: int = 1920,
) -> tuple[int, int]:
    """Compute even-pixel (crop_w, crop_h) matching target aspect ratio inside source frame."""
    target_aspect = target_width / float(target_height)
    source_aspect = source_width / float(source_height)
    if source_aspect >= target_aspect:
        crop_h = source_height - (source_height % 2)
        crop_w = int(round(crop_h * target_aspect))
        crop_w = min(source_width, max(2, crop_w - (crop_w % 2)))
    else:
        crop_w = source_width - (source_width % 2)
        crop_h = int(round(crop_w / target_aspect))
        crop_h = min(source_height, max(2, crop_h - (crop_h % 2)))
    return crop_w, crop_h


def clamp_crop_x(center_x: float, crop_w: int, source_width: int) -> int:
    """Center a crop window on center_x and clamp cleanly to [0, source_width - crop_w]."""
    max_x = max(0, source_width - crop_w)
    raw_x = int(round(center_x - crop_w / 2.0))
    return max(0, min(max_x, raw_x))


def build_preset_crop_plan(
    video_path: Path,
    *,
    crop_mode: CropMode,
    target_width: int = 1080,
    target_height: int = 1920,
    custom_x: float = 0.5,
    custom_y: float = 0.5,
    custom_width: float = 1.0,
) -> ActiveSpeakerPlan:
    """Build a simple crop plan using preset positions (no face detection).
    
    This is much faster than active speaker detection and suitable for
    fixed-camera podcast seasons where the speaker positions are known.
    
    Args:
        video_path: Path to video file.
        crop_mode: Preset crop position (center, left, right, custom).
        target_width: Output width.
        target_height: Output height.
        custom_x: Normalized X center for custom crop (0-1).
        custom_y: Normalized Y center for custom crop (0-1).
        custom_width: Width ratio for custom crop (0-1).
    
    Returns:
        ActiveSpeakerPlan with single preset crop interval.
    """
    import cv2
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    
    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / fps if (total_frames > 0 and fps > 0) else 0.0
    finally:
        cap.release()
    
    crop_w, crop_h = compute_crop_dimensions(src_w, src_h, target_width, target_height)
    
    # Compute crop position based on mode
    if crop_mode == "center":
        center_x = src_w / 2.0
    elif crop_mode == "left":
        # Left third of frame
        center_x = src_w / 3.0
    elif crop_mode == "right":
        # Right third of frame
        center_x = (2 * src_w) / 3.0
    elif crop_mode == "custom":
        # Custom normalized position
        center_x = custom_x * src_w
    else:
        # Default to center
        center_x = src_w / 2.0
    
    crop_x = clamp_crop_x(center_x, crop_w, src_w)
    crop_y = max(0, (src_h - crop_h) // 2)
    
    # Adjust for custom width if specified
    if crop_mode == "custom" and custom_width < 1.0:
        # Scale crop dimensions
        scaled_crop_w = int(crop_w * custom_width)
        scaled_crop_w = scaled_crop_w - (scaled_crop_w % 2)  # Ensure even
        crop_x = clamp_crop_x(center_x, scaled_crop_w, src_w)
    
    return ActiveSpeakerPlan(
        source_width=src_w,
        source_height=src_h,
        duration=duration,
        crop_width=crop_w,
        crop_height=crop_h,
        scene_cuts=[],
        crop_intervals=[
            CropInterval(
                start=0.0,
                end=duration,
                crop_x=crop_x,
                crop_y=crop_y,
                crop_w=crop_w,
                crop_h=crop_h,
                track_id=None,
                faces_in_scene=0,
                reason=f"preset_{crop_mode}",
                speaker_score=0.0,
            )
        ],
        detector_backend="preset",
        lip_backend="none",
    )


def apply_temporal_smoothing(
    intervals: list[CropInterval],
    smoothing_frames: int = 3,
    fps: float = 30.0,
) -> list[CropInterval]:
    """Apply temporal smoothing to crop intervals to reduce jitter.
    
    This merges very short intervals and smooths crop position transitions
    to avoid jarring movements.
    
    Args:
        intervals: List of crop intervals to smooth.
        smoothing_frames: Number of frames to use for smoothing window.
        fps: Video frame rate.
    
    Returns:
        Smoothed list of crop intervals.
    """
    if len(intervals) <= 1 or smoothing_frames <= 0:
        return intervals
    
    min_duration = smoothing_frames / fps
    
    # First pass: merge very short intervals into neighbors
    merged: list[CropInterval] = []
    for iv in intervals:
        duration = iv.end - iv.start
        if not merged:
            merged.append(iv)
        elif duration < min_duration:
            # Merge into previous interval
            merged[-1].end = iv.end
        elif (
            abs(iv.crop_x - merged[-1].crop_x) <= 16
            and iv.crop_y == merged[-1].crop_y
        ):
            # Very similar crop position, merge
            merged[-1].end = iv.end
        else:
            merged.append(iv)
    
    return merged


def detect_scene_cuts_from_signals(
    timestamps: list[float],
    spatial_diffs: list[float],
    hist_corrs: list[float],
    *,
    spatial_threshold: float = 0.145,
    hist_corr_threshold: float = 0.72,
    min_scene_seconds: float = 0.25,
    known_cut_times: list[float] | None = None,
    duration: float | None = None,
) -> list[float]:
    """Identify hard scene-cut timestamps from frame-to-frame visual change signals."""
    cuts: list[float] = []
    last_cut = 0.0
    for t, sdiff, hcorr in zip(timestamps, spatial_diffs, hist_corrs):
        if t <= 0.05:
            continue
        if (sdiff >= spatial_threshold or hcorr < hist_corr_threshold) and (
            t - last_cut >= min_scene_seconds
        ):
            cuts.append(float(t))
            last_cut = float(t)

    # Merge guaranteed known cut times (e.g. Cold-Open -> Main boundary)
    if known_cut_times:
        for kt in known_cut_times:
            if kt <= 0.05:
                continue
            if duration is not None and kt >= duration - 0.05:
                continue
            # If a visual cut was already detected within 0.25s, replace it with exact known cut
            replaced = False
            for idx, existing in enumerate(cuts):
                if abs(existing - kt) <= 0.25:
                    cuts[idx] = float(kt)
                    replaced = True
                    break
            if not replaced:
                cuts.append(float(kt))
        cuts = sorted(set(cuts))
    return cuts


def build_editorial_crop_plan(
    scenes: list[tuple[float, float, list[SceneTrack]]],
    *,
    source_width: int,
    source_height: int,
    duration: float,
    target_width: int = 1080,
    target_height: int = 1920,
    min_hold_seconds: float = 1.8,
    switch_hysteresis: float = 1.25,
    rolling_window_seconds: float = 0.65,
    min_speech_score: float = 0.015,
    min_tail_seconds: float = 0.65,
    merge_px_tolerance: int = 16,
) -> list[CropInterval]:
    """Build a continuous, editorial 9:16 crop timeline from per-scene face tracks.

    Rules:
    - Snap immediately at every hard scene cut.
    - 0 faces in scene -> center crop fallback.
    - 1 face in scene -> lock to that face's median_cx for the entire scene.
    - 2+ faces in scene -> pick active speaker with rolling lip-activity window,
      minimum hold duration, and challenger hysteresis.
    - Lock crop_x to each speaker's median_cx (clean multi-cam hard cuts, no jitter).
    """
    crop_w, crop_h = compute_crop_dimensions(
        source_width, source_height, target_width, target_height
    )
    center_x = max(0, (source_width - crop_w) // 2)
    crop_y = max(0, (source_height - crop_h) // 2)

    if duration <= 0.0:
        return []
    if not scenes:
        return [
            CropInterval(
                start=0.0,
                end=duration,
                crop_x=center_x,
                crop_y=crop_y,
                crop_w=crop_w,
                crop_h=crop_h,
                track_id=None,
                faces_in_scene=0,
                reason="fallback_center",
                speaker_score=0.0,
            )
        ]

    intervals: list[CropInterval] = []

    for scene_idx, (sc_start, sc_end, raw_tracks) in enumerate(scenes):
        sc_start = max(0.0, float(sc_start))
        sc_end = min(duration, float(sc_end))
        if sc_end - sc_start <= 1e-3:
            continue

        # Filter out one-frame noise tracks when real tracks exist
        valid_tracks = [t for t in raw_tracks if len(t.samples) >= 2]
        if not valid_tracks:
            valid_tracks = [t for t in raw_tracks if len(t.samples) >= 1]

        scene_reason = "initial" if scene_idx == 0 else "scene_cut"

        if not valid_tracks:
            intervals.append(
                CropInterval(
                    start=sc_start,
                    end=sc_end,
                    crop_x=center_x,
                    crop_y=crop_y,
                    crop_w=crop_w,
                    crop_h=crop_h,
                    track_id=None,
                    faces_in_scene=0,
                    reason="fallback_center",
                    speaker_score=0.0,
                )
            )
            continue

        if len(valid_tracks) == 1:
            trk = valid_tracks[0]
            mean_act = (
                float(sum(s.activity for s in trk.samples) / len(trk.samples))
                if trk.samples
                else 0.0
            )
            intervals.append(
                CropInterval(
                    start=sc_start,
                    end=sc_end,
                    crop_x=clamp_crop_x(trk.median_cx, crop_w, source_width),
                    crop_y=crop_y,
                    crop_w=crop_w,
                    crop_h=crop_h,
                    track_id=trk.track_id,
                    faces_in_scene=1,
                    reason=scene_reason,
                    speaker_score=mean_act,
                )
            )
            continue

        # Multi-person scene: collect sorted unique sample times
        sample_times = sorted({s.time for trk in valid_tracks for s in trk.samples})
        if not sample_times:
            trk = valid_tracks[0]
            intervals.append(
                CropInterval(
                    start=sc_start,
                    end=sc_end,
                    crop_x=clamp_crop_x(trk.median_cx, crop_w, source_width),
                    crop_y=crop_y,
                    crop_w=crop_w,
                    crop_h=crop_h,
                    track_id=trk.track_id,
                    faces_in_scene=len(valid_tracks),
                    reason=scene_reason,
                    speaker_score=0.0,
                )
            )
            continue

        half_win = rolling_window_seconds / 2.0

        def _window_score(trk: SceneTrack, t_center: float) -> tuple[float, int]:
            vals = [
                s.activity
                for s in trk.samples
                if (t_center - half_win) <= s.time <= (t_center + half_win)
            ]
            if not vals:
                return 0.0, 0
            return float(sum(vals) / len(vals)), len(vals)

        # Pick initial active speaker over the opening hold window (so we don't lock onto a blink at t=0)
        opening_end = min(sc_end, sc_start + max(0.8, min_hold_seconds))
        best_init_track = valid_tracks[0]
        best_init_score = -1.0
        for trk in valid_tracks:
            opening_vals = [s.activity for s in trk.samples if sc_start <= s.time <= opening_end]
            # Weight mean activity slightly by presence so a 1-frame cameo doesn't beat a full speaker
            score = (
                float(sum(opening_vals) / len(opening_vals))
                if opening_vals
                else 0.0
            )
            if score > best_init_score or (
                score == best_init_score and len(trk.samples) > len(best_init_track.samples)
            ):
                best_init_score = score
                best_init_track = trk

        current_track = best_init_track
        shot_start = sc_start
        shot_reason = scene_reason
        shot_score = max(0.0, best_init_score)

        for t in sample_times:
            if t <= shot_start:
                continue
            held = t - shot_start
            remaining = sc_end - t
            if remaining < min_tail_seconds:
                break

            cur_score, cur_cnt = _window_score(current_track, t)
            # Check if current speaker has disappeared for >0.8s
            recent_cur = any(abs(s.time - t) <= 0.8 for s in current_track.samples)
            can_switch = (held >= min_hold_seconds) or (not recent_cur and held >= 0.6)
            if not can_switch:
                continue

            best_challenger: SceneTrack | None = None
            best_challenger_score = 0.0
            for trk in valid_tracks:
                if trk.track_id == current_track.track_id:
                    continue
                sc_val, sc_cnt = _window_score(trk, t)
                if sc_cnt == 0:
                    continue
                if sc_val > best_challenger_score:
                    best_challenger_score = sc_val
                    best_challenger = trk

            if best_challenger is None:
                continue

            must_switch = not recent_cur and best_challenger_score >= min_speech_score * 0.5
            beats_hysteresis = (
                best_challenger_score >= min_speech_score
                and best_challenger_score > max(cur_score, 1e-6) * switch_hysteresis
            )
            if must_switch or beats_hysteresis:
                intervals.append(
                    CropInterval(
                        start=shot_start,
                        end=t,
                        crop_x=clamp_crop_x(current_track.median_cx, crop_w, source_width),
                        crop_y=crop_y,
                        crop_w=crop_w,
                        crop_h=crop_h,
                        track_id=current_track.track_id,
                        faces_in_scene=len(valid_tracks),
                        reason=shot_reason,
                        speaker_score=shot_score,
                    )
                )
                current_track = best_challenger
                shot_start = t
                shot_reason = "speaker_switch"
                shot_score = best_challenger_score

        # Close final shot of this scene
        intervals.append(
            CropInterval(
                start=shot_start,
                end=sc_end,
                crop_x=clamp_crop_x(current_track.median_cx, crop_w, source_width),
                crop_y=crop_y,
                crop_w=crop_w,
                crop_h=crop_h,
                track_id=current_track.track_id,
                faces_in_scene=len(valid_tracks),
                reason=shot_reason,
                speaker_score=shot_score,
            )
        )

    # Ensure exact continuous timeline [0.0, duration] and merge near-identical adjacent shots
    merged: list[CropInterval] = []
    for iv in intervals:
        if not merged:
            iv.start = 0.0
            merged.append(iv)
            continue
        prev = merged[-1]
        # Snap any tiny float gap
        iv.start = prev.end
        if (
            iv.reason == "speaker_switch"
            and abs(iv.crop_x - prev.crop_x) <= merge_px_tolerance
            and iv.crop_y == prev.crop_y
            and iv.crop_w == prev.crop_w
            and iv.crop_h == prev.crop_h
        ):
            prev.end = iv.end
        else:
            merged.append(iv)

    if merged:
        merged[-1].end = duration
    return merged


def _default_models_dir() -> Path:
    env_dir = os.environ.get("PODCLIP_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "podclip" / "models"


def _ensure_model_file(filename: str, url: str, models_dir: Path | None = None) -> Path | None:
    """Return local path to a cached model file, downloading it once if needed."""
    cache_dir = models_dir or _default_models_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / filename
    if target.is_file() and target.stat().st_size > 10_000:
        return target
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        logger.info("Downloading active-speaker model %s -> %s", filename, target)
        req = urllib.request.Request(url, headers={"User-Agent": "podclip/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp, tmp.open("wb") as fh:
            fh.write(resp.read())
        tmp.replace(target)
        return target
    except Exception as exc:
        logger.warning("Could not download model %s (%s); falling back.", filename, exc)
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return None


def _extract_audio_rms_envelope(
    video_path: Path,
    sample_times: list[float],
    *,
    window_seconds: float = 0.24,
) -> list[float]:
    """Compute normalized [0.15, 1.0] speech-energy weights at each sampled timestamp."""
    if not sample_times:
        return []
    sr = 16000
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sr),
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=60,
        )
        if proc.returncode != 0 or not proc.stdout:
            return [1.0] * len(sample_times)
        pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        if pcm.size == 0:
            return [1.0] * len(sample_times)
    except Exception:
        return [1.0] * len(sample_times)

    half_n = max(1, int(round(sr * window_seconds / 2.0)))
    raw_rms: list[float] = []
    for t in sample_times:
        center = int(round(t * sr))
        lo = max(0, center - half_n)
        hi = min(pcm.size, center + half_n)
        if hi <= lo:
            raw_rms.append(0.0)
        else:
            seg = pcm[lo:hi]
            raw_rms.append(float(np.sqrt(np.mean(seg * seg))))

    arr = np.asarray(raw_rms, dtype=np.float32)
    ref = float(np.percentile(arr, 95)) if arr.size else 0.0
    if ref <= 1e-6:
        return [1.0] * len(sample_times)
    norm = np.clip(arr / ref, 0.0, 1.0)
    # Soft speech gate: active audio -> 1.0, silence -> 0.15
    weights = 0.15 + 0.85 * norm
    return [float(w) for w in weights]


def _extract_normalized_roi(
    gray_frame: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
    y_lo: float,
    y_hi: float,
    x_lo: float = 0.22,
    x_hi: float = 0.78,
) -> np.ndarray | None:
    """Extract an illumination-normalized 32x24 grayscale patch inside a face bounding box."""
    import cv2

    fh, fw = gray_frame.shape[:2]
    rx1 = max(0, min(fw - 1, int(round(x + w * x_lo))))
    rx2 = max(rx1 + 2, min(fw, int(round(x + w * x_hi))))
    ry1 = max(0, min(fh - 1, int(round(y + h * y_lo))))
    ry2 = max(ry1 + 2, min(fh, int(round(y + h * y_hi))))
    patch = gray_frame[ry1:ry2, rx1:rx2]
    if patch.size == 0:
        return None
    resized = cv2.resize(patch, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    std = float(np.std(resized))
    if std < 1e-3:
        return resized - float(np.mean(resized))
    return (resized - float(np.mean(resized))) / std


def plan_active_speaker_crops(
    video_path: Path,
    *,
    target_width: int = 1080,
    target_height: int = 1920,
    sample_fps: float = 6.0,
    min_hold_seconds: float = 1.8,
    switch_hysteresis: float = 1.25,
    known_cut_times: list[float] | None = None,
    models_dir: Path | None = None,
    frame_stride: int = 1,
    detection_scale: float = 0.5,
    temporal_smoothing_frames: int = 3,
    crop_mode: CropMode = "active_speaker",
    custom_x: float = 0.5,
    custom_y: float = 0.5,
    custom_width: float = 1.0,
) -> ActiveSpeakerPlan:
    """Analyze a concatenated clip video and produce an editorial 9:16 active-speaker crop plan.
    
    Args:
        video_path: Path to video file.
        target_width: Output width.
        target_height: Output height.
        sample_fps: Frame sample rate for analysis.
        min_hold_seconds: Minimum time to hold on a speaker before switching.
        switch_hysteresis: Activity ratio required to switch speakers.
        known_cut_times: Known scene cut timestamps.
        models_dir: Directory for model files.
        frame_stride: Sample every Nth frame (1=all, higher=faster but less accurate).
        detection_scale: Downscale factor for face detection (0.5=half size, faster).
        temporal_smoothing_frames: Frames to smooth crop transitions.
        crop_mode: Crop mode (active_speaker, center, left, right, custom).
        custom_x: Custom crop center X (0-1).
        custom_y: Custom crop center Y (0-1).
        custom_width: Custom crop width ratio (0-1).
    
    Returns:
        ActiveSpeakerPlan with crop intervals.
    """
    import cv2
    
    # For non-active_speaker modes, use fast preset crop
    if crop_mode != "active_speaker":
        return build_preset_crop_plan(
            video_path,
            crop_mode=crop_mode,
            target_width=target_width,
            target_height=target_height,
            custom_x=custom_x,
            custom_y=custom_y,
            custom_width=custom_width,
        )

    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for active-speaker analysis: {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if (total_frames > 0 and fps > 0) else 0.0

    crop_w, crop_h = compute_crop_dimensions(src_w, src_h, target_width, target_height)

    # Set up face detector (YuNet primary, Haar fallback)
    yunet_path = _ensure_model_file(YUNET_MODEL_NAME, YUNET_MODEL_URL, models_dir=models_dir)
    yunet = None
    haar = None
    detector_backend = "haar"
    if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
        try:
            yunet = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                (640, 360),
                score_threshold=0.45,
                nms_threshold=0.3,
                top_k=10,
            )
            detector_backend = "yunet"
        except Exception as exc:
            logger.warning("YuNet init failed (%s); falling back to Haar.", exc)
            yunet = None

    if yunet is None:
        haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
        )

    # Set up optional MediaPipe FaceLandmarker for precise inner-lip MAR + jawOpen
    landmarker = None
    mp_mod = None
    lip_backend = "roi_diff"
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        lm_path = _ensure_model_file(
            FACE_LANDMARKER_NAME, FACE_LANDMARKER_URL, models_dir=models_dir
        )
        if lm_path is not None:
            base_opts = mp_python.BaseOptions(model_asset_path=str(lm_path))
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=base_opts,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.25,
                min_face_presence_confidence=0.25,
                output_face_blendshapes=True,
            )
            landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
            mp_mod = mp
            lip_backend = "mediapipe+roi"
    except Exception as exc:
        logger.debug("MediaPipe FaceLandmarker unavailable (%s); using mouth-ROI motion.", exc)

    # Pass 1: single sequential read for frame-accurate scene cuts + sampled frames
    # Apply frame_stride to further reduce frames to process
    base_sample_step = max(1, int(round(fps / max(1.0, sample_fps))))
    sample_step = base_sample_step * max(1, frame_stride)
    cut_timestamps: list[float] = []
    spatial_diffs: list[float] = []
    hist_corrs: list[float] = []
    
    # Apply detection_scale for faster face detection
    det_scale = max(0.25, min(1.0, detection_scale))

    prev_tiny_gray: np.ndarray | None = None
    prev_hist: np.ndarray | None = None

    # Store sampled frames' detections along with their timestamp
    sampled_records: list[tuple[float, list[tuple[float, float, float, float, float, float | None, float | None, np.ndarray | None, np.ndarray | None]]]] = []

    # det_scale already set above from detection_scale parameter
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_idx / fps

            # Frame-accurate scene-cut signals on tiny 64x36 thumbnail
            tiny = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            tiny_gray = cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY).astype(np.float32)
            tiny_hsv = cv2.cvtColor(tiny, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([tiny_hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)

            if prev_tiny_gray is not None and prev_hist is not None:
                sdiff = float(np.mean(np.abs(tiny_gray - prev_tiny_gray)) / 255.0)
                hcorr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                cut_timestamps.append(t)
                spatial_diffs.append(sdiff)
                hist_corrs.append(hcorr)
            prev_tiny_gray = tiny_gray
            prev_hist = hist

            # Sampled face detection & lip feature extraction
            if frame_idx % sample_step == 0:
                boxes: list[tuple[float, float, float, float, float]] = []
                if yunet is not None:
                    small = (
                        frame
                        if det_scale == 1.0
                        else cv2.resize(
                            frame,
                            (int(round(src_w * det_scale)), int(round(src_h * det_scale))),
                        )
                    )
                    yunet.setInputSize((small.shape[1], small.shape[0]))
                    _, faces = yunet.detect(small)
                    if faces is not None:
                        for f in faces:
                            x, y, bw, bh = f[:4] / det_scale
                            score = float(f[-1])
                            if bw >= 30 and bh >= 30:
                                boxes.append((float(x), float(y), float(bw), float(bh), score))
                elif haar is not None:
                    gray_det = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = haar.detectMultiScale(gray_det, 1.1, 4, minSize=(48, 48))
                    for (x, y, bw, bh) in faces:
                        boxes.append((float(x), float(y), float(bw), float(bh), 0.8))

                gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if boxes else None
                frame_feats = []
                for (x, y, bw, bh, score) in boxes:
                    mar: float | None = None
                    jaw: float | None = None
                    if landmarker is not None and mp_mod is not None:
                        pad = 0.40
                        x1 = max(0, int(round(x - bw * pad)))
                        y1 = max(0, int(round(y - bh * pad)))
                        x2 = min(src_w, int(round(x + bw * (1.0 + pad))))
                        y2 = min(src_h, int(round(y + bh * (1.0 + pad))))
                        if x2 - x1 >= 24 and y2 - y1 >= 24:
                            crop_rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                            mp_img = mp_mod.Image(
                                image_format=mp_mod.ImageFormat.SRGB, data=crop_rgb
                            )
                            mp_res = landmarker.detect(mp_img)
                            if mp_res.face_landmarks:
                                lms = mp_res.face_landmarks[0]
                                v_dist = abs(lms[14].y - lms[13].y)
                                h_dist = max(1e-4, abs(lms[308].x - lms[78].x))
                                mar = float(v_dist / h_dist)
                                if mp_res.face_blendshapes:
                                    for bs in mp_res.face_blendshapes[0]:
                                        if bs.category_name == "jawOpen":
                                            jaw = float(bs.score)
                                            break
                    mouth_roi = (
                        _extract_normalized_roi(gray_full, x, y, bw, bh, 0.58, 0.88)
                        if gray_full is not None
                        else None
                    )
                    upper_roi = (
                        _extract_normalized_roi(gray_full, x, y, bw, bh, 0.18, 0.48)
                        if gray_full is not None
                        else None
                    )
                    frame_feats.append((x, y, bw, bh, score, mar, jaw, mouth_roi, upper_roi))

                sampled_records.append((t, frame_feats))

            frame_idx += 1
    finally:
        cap.release()
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:
                pass

    if frame_idx > 0 and fps > 0:
        duration = max(duration, frame_idx / fps)

    scene_cuts = detect_scene_cuts_from_signals(
        cut_timestamps,
        spatial_diffs,
        hist_corrs,
        known_cut_times=known_cut_times,
        duration=duration,
    )

    # Extract audio speech weights aligned to sampled_records
    sample_times = [rec[0] for rec in sampled_records]
    audio_weights = _extract_audio_rms_envelope(video_path, sample_times)

    # Partition sampled_records into scenes and build per-scene FaceTracks
    boundaries = [0.0] + scene_cuts + [duration]
    scenes_out: list[tuple[float, float, list[SceneTrack]]] = []
    next_track_id = 1

    for sc_i in range(len(boundaries) - 1):
        sc_start = boundaries[sc_i]
        sc_end = boundaries[sc_i + 1]
        if sc_end - sc_start <= 1e-3:
            continue

        tracks: list[SceneTrack] = []
        # Per-track previous lip features for temporal delta scoring
        prev_state: dict[int, tuple[float | None, float | None, np.ndarray | None, np.ndarray | None]] = {}

        for (t, feats), a_weight in zip(sampled_records, audio_weights):
            if t < sc_start - 1e-4 or t >= sc_end:
                continue

            used_tracks: set[int] = set()
            for (x, y, bw, bh, _score, mar, jaw, mouth_roi, upper_roi) in feats:
                cx = x + bw / 2.0
                cy = y + bh / 2.0

                # Match to closest existing track in this scene
                best_trk: SceneTrack | None = None
                best_dist = float("inf")
                for trk in tracks:
                    if trk.track_id in used_tracks:
                        continue
                    last_s = trk.samples[-1]
                    max_dx = max(bw * 0.9, src_w * 0.08)
                    max_dy = max(bh * 0.9, src_h * 0.12)
                    dx = abs(cx - last_s.cx)
                    dy = abs(cy - last_s.cy)
                    if dx <= max_dx and dy <= max_dy:
                        dist = (dx / max_dx) ** 2 + (dy / max_dy) ** 2
                        if dist < best_dist:
                            best_dist = dist
                            best_trk = trk

                if best_trk is None:
                    best_trk = SceneTrack(track_id=next_track_id)
                    next_track_id += 1
                    tracks.append(best_trk)

                used_tracks.add(best_trk.track_id)

                # Compute lip activity delta vs previous observation of this track
                prev_mar, prev_jaw, prev_mouth, prev_upper = prev_state.get(
                    best_trk.track_id, (None, None, None, None)
                )

                roi_motion = 0.0
                if mouth_roi is not None and prev_mouth is not None:
                    m_diff = float(np.mean(np.abs(mouth_roi - prev_mouth)))
                    u_diff = (
                        float(np.mean(np.abs(upper_roi - prev_upper)))
                        if (upper_roi is not None and prev_upper is not None)
                        else 0.0
                    )
                    roi_motion = max(0.0, m_diff - 0.55 * u_diff) * 0.35

                mp_motion: float | None = None
                if mar is not None:
                    mar_delta = abs(mar - prev_mar) if prev_mar is not None else 0.0
                    jaw_val = jaw if jaw is not None else 0.0
                    jaw_delta = (
                        abs(jaw_val - prev_jaw)
                        if (jaw is not None and prev_jaw is not None)
                        else 0.0
                    )
                    mp_motion = (
                        mar_delta * 2.5
                        + jaw_delta * 1.5
                        + mar * 0.25
                        + jaw_val * 0.20
                    )

                if mp_motion is not None:
                    visual_activity = 0.80 * mp_motion + 0.20 * roi_motion
                else:
                    visual_activity = roi_motion

                weighted_activity = visual_activity * a_weight
                best_trk.samples.append(
                    TrackSample(
                        time=t,
                        cx=cx,
                        cy=cy,
                        w=bw,
                        h=bh,
                        activity=weighted_activity,
                    )
                )
                prev_state[best_trk.track_id] = (mar, jaw, mouth_roi, upper_roi)

        scenes_out.append((sc_start, sc_end, tracks))

    crop_intervals = build_editorial_crop_plan(
        scenes_out,
        source_width=src_w,
        source_height=src_h,
        duration=duration,
        target_width=target_width,
        target_height=target_height,
        min_hold_seconds=min_hold_seconds,
        switch_hysteresis=switch_hysteresis,
    )

    # Apply temporal smoothing if requested
    if temporal_smoothing_frames > 0:
        crop_intervals = apply_temporal_smoothing(
            crop_intervals,
            smoothing_frames=temporal_smoothing_frames,
            fps=fps,
        )
    
    return ActiveSpeakerPlan(
        source_width=src_w,
        source_height=src_h,
        duration=duration,
        crop_width=crop_w,
        crop_height=crop_h,
        scene_cuts=scene_cuts,
        crop_intervals=crop_intervals,
        detector_backend=detector_backend,
        lip_backend=lip_backend,
    )
