"""Hardware video encoding detection and configuration.

Detects available hardware encoders on the system:
- h264_videotoolbox on macOS Apple Silicon
- h264_nvenc on NVIDIA GPUs
- h264_vaapi on Intel/AMD GPUs (Linux)
- Fallback to libx264 (CPU)
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal


EncoderName = Literal["h264_videotoolbox", "h264_nvenc", "h264_vaapi", "libx264"]


@dataclass
class EncoderConfig:
    """Configuration for a video encoder."""
    name: EncoderName
    is_hardware: bool
    preset: str
    crf_or_quality: str
    extra_args: list[str]


# Encoder presets optimized for speed while maintaining reasonable quality
ENCODER_CONFIGS: dict[EncoderName, EncoderConfig] = {
    "h264_videotoolbox": EncoderConfig(
        name="h264_videotoolbox",
        is_hardware=True,
        preset="",  # VideoToolbox doesn't use preset
        crf_or_quality="-q:v 65",  # Quality scale 1-100 (higher = better)
        extra_args=["-allow_sw", "1"],  # Allow software fallback
    ),
    "h264_nvenc": EncoderConfig(
        name="h264_nvenc",
        is_hardware=True,
        preset="-preset p4",  # Balanced preset
        crf_or_quality="-cq 23",  # Constant quality mode
        extra_args=["-rc:v", "vbr"],
    ),
    "h264_vaapi": EncoderConfig(
        name="h264_vaapi",
        is_hardware=True,
        preset="",
        crf_or_quality="-qp 23",
        extra_args=["-vaapi_device", "/dev/dri/renderD128"],
    ),
    "libx264": EncoderConfig(
        name="libx264",
        is_hardware=False,
        preset="-preset veryfast",
        crf_or_quality="-crf 23",
        extra_args=[],
    ),
}


@lru_cache(maxsize=1)
def detect_available_encoders() -> list[EncoderName]:
    """Detect which hardware encoders are available on this system.
    
    Returns:
        List of available encoder names, ordered by preference.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return ["libx264"]
    
    available: list[EncoderName] = []
    
    # Check platform-specific hardware encoders
    system = platform.system()
    machine = platform.machine()
    
    if system == "Darwin":
        # macOS - check for VideoToolbox
        if _check_encoder_available("h264_videotoolbox"):
            available.append("h264_videotoolbox")
    
    elif system == "Linux":
        # Linux - check for NVENC and VAAPI
        if _check_encoder_available("h264_nvenc"):
            available.append("h264_nvenc")
        if _check_encoder_available("h264_vaapi"):
            available.append("h264_vaapi")
    
    elif system == "Windows":
        # Windows - check for NVENC
        if _check_encoder_available("h264_nvenc"):
            available.append("h264_nvenc")
    
    # libx264 is always available as fallback
    available.append("libx264")
    
    return available


def _check_encoder_available(encoder: str) -> bool:
    """Check if a specific encoder is available and functional via ffmpeg.
    
    This not only checks if ffmpeg lists the encoder, but also verifies it
    can actually initialize (e.g., NVENC requires CUDA libraries to be loaded).
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    
    try:
        # First check if encoder is listed
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if encoder not in proc.stdout:
            return False
        
        # For hardware encoders, do a quick initialization test
        # This catches cases where the encoder is listed but libraries are missing
        # (e.g., h264_nvenc without CUDA installed)
        if encoder in ("h264_nvenc", "h264_vaapi", "h264_videotoolbox"):
            # Try to initialize the encoder with minimal settings
            # -f null means no output file, we just want to test initialization
            test_proc = subprocess.run(
                [
                    ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=black:size=64x64:duration=0.01",
                    "-c:v", encoder,
                    "-frames:v", "1",
                    "-f", "null", "-"
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            # If the encoder failed to initialize, it will return non-zero
            # or stderr will contain error about missing libraries
            if test_proc.returncode != 0:
                return False
            if "Cannot load" in test_proc.stderr or "Error" in test_proc.stderr:
                return False
        
        return True
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def get_best_encoder(preferred: str = "auto") -> EncoderConfig:
    """Get the best available encoder configuration.
    
    Args:
        preferred: Preferred encoder ("auto", "videotoolbox", "libx264", etc.)
    
    Returns:
        EncoderConfig for the selected encoder.
    """
    available = detect_available_encoders()
    
    if preferred == "auto":
        # Use the first available (highest priority) encoder
        return ENCODER_CONFIGS[available[0]]
    
    if preferred == "videotoolbox" and "h264_videotoolbox" in available:
        return ENCODER_CONFIGS["h264_videotoolbox"]
    
    if preferred == "nvenc" and "h264_nvenc" in available:
        return ENCODER_CONFIGS["h264_nvenc"]
    
    if preferred == "vaapi" and "h264_vaapi" in available:
        return ENCODER_CONFIGS["h264_vaapi"]
    
    if preferred == "libx264":
        return ENCODER_CONFIGS["libx264"]
    
    # Fallback to best available
    return ENCODER_CONFIGS[available[0]]


def build_encoder_args(config: EncoderConfig) -> list[str]:
    """Build ffmpeg encoder arguments from config.
    
    Args:
        config: EncoderConfig to use.
    
    Returns:
        List of ffmpeg arguments for the encoder.
    """
    args = ["-c:v", config.name]
    
    if config.preset:
        args.extend(config.preset.split())
    
    if config.crf_or_quality:
        args.extend(config.crf_or_quality.split())
    
    args.extend(config.extra_args)
    
    # Common output settings
    args.extend(["-pix_fmt", "yuv420p"])
    
    return args


def get_optimal_render_workers() -> int:
    """Determine optimal number of parallel render workers.
    
    For hardware encoding, we can run more parallel renders since the GPU
    handles the encoding workload. For CPU encoding, limit based on cores.
    
    Returns:
        Recommended number of parallel render workers.
    """
    available = detect_available_encoders()
    best_encoder = available[0] if available else "libx264"
    
    cpu_count = os.cpu_count() or 4
    
    if best_encoder in {"h264_videotoolbox", "h264_nvenc"}:
        # Hardware encoding can handle more parallel renders
        # On Apple Silicon, VideoToolbox is very efficient
        if best_encoder == "h264_videotoolbox":
            return min(6, max(2, cpu_count // 2))
        else:
            return min(4, max(2, cpu_count // 3))
    elif best_encoder == "h264_vaapi":
        return min(3, max(1, cpu_count // 4))
    else:
        # CPU encoding - be conservative
        return min(2, max(1, cpu_count // 4))


def is_apple_silicon() -> bool:
    """Check if running on Apple Silicon Mac."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def get_encoder_description(encoder: EncoderName) -> str:
    """Get a human-readable description of an encoder."""
    descriptions = {
        "h264_videotoolbox": "Apple VideoToolbox (Apple Silicon GPU)",
        "h264_nvenc": "NVIDIA NVENC (NVIDIA GPU)",
        "h264_vaapi": "VA-API (Intel/AMD GPU)",
        "libx264": "libx264 (CPU)",
    }
    return descriptions.get(encoder, encoder)
