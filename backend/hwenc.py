"""Which video encoders ffmpeg can really use on this machine, and the best one for a codec.

Why this exists: most Linux ffmpeg builds list `h264_nvenc`, `hevc_nvenc` and `av1_nvenc` in `ffmpeg -encoders` even on a
computer without an NVIDIA card (the NVENC code is compiled in and loads the driver only when it is used). Trusting that list
made every export fail on such a machine. Here a hardware encoder counts only after it has encoded a few frames for real.

    usable()            the encoders that work, e.g. frozenset({"h264_nvenc", "libx264", ...})
    has("h264_nvenc")   one of them
    pick("hevc")        the encoder to use for a codec family: the graphics card's when it works, else the processor's
                        ("hevc" -> "hevc_nvenc" or "libx265"); a full encoder name is accepted too and falls back the same way

The answer is worked out once per process (a few tenths of a second per hardware encoder). Setting the environment variable
VIDEOSTUDIO_SOFTWARE_ONLY=1 skips the graphics card entirely, which helps when its driver is broken or busy with something else.
"""
from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from typing import Dict, FrozenSet, Optional, Tuple

HARDWARE = ("h264_nvenc", "hevc_nvenc", "av1_nvenc")
SOFTWARE = ("libx264", "libx265", "libsvtav1", "libvpx-vp9")

# codec family -> (hardware encoder, processor encoder), best first
FAMILIES: Dict[str, Tuple[str, str]] = {
    "h264": ("h264_nvenc", "libx264"),
    "hevc": ("hevc_nvenc", "libx265"),
    "av1": ("av1_nvenc", "libsvtav1"),
}


def _listed() -> str:
    try:
        return subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _works(encoder: str) -> bool:
    """Encode three small black frames with `encoder` and throw them away: True when ffmpeg finished without an error."""
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:r=30:d=0.2", "-frames:v", "3",
           "-pix_fmt", "yuv420p", "-c:v", encoder, "-f", "null", "-"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@lru_cache(maxsize=1)
def usable() -> FrozenSet[str]:
    listed = _listed()
    names = {name for name in SOFTWARE if name in listed}
    if os.environ.get("VIDEOSTUDIO_SOFTWARE_ONLY", "").strip() not in ("1", "true", "yes"):
        names |= {name for name in HARDWARE if name in listed and _works(name)}
    return frozenset(names)


def has(encoder: str) -> bool:
    return encoder in usable()


def pick(codec: str, default: str = "libx264") -> str:
    """The encoder to use for `codec` (a family name such as "h264", or an encoder name such as "hevc_nvenc").

    Order: the asked encoder when it works; else the other encoder of its family (card <-> processor); else `default`.
    `pick("av1_nvenc")` on a machine without the card gives "libsvtav1" when that is built in, else "libx264"."""
    found = usable()
    family = FAMILIES.get(codec) or next((pair for pair in FAMILIES.values() if codec in pair), None)
    if family is None:
        return codec if codec in found else default
    order = (codec,) + family if codec not in FAMILIES else family
    return next((name for name in order if name in found), default)


def is_hardware(encoder: str) -> bool:
    return encoder in HARDWARE


# What ffmpeg says when the card refuses an encoder: a model loaded into the card is the usual reason on a small GPU.
_GPU_FAILURE_HINTS = ("cuda", "nvenc", "no capable devices", "cannot load libcuda", "out of memory")


def gpu_failed(text: str) -> bool:
    """Whether an export's error text says the graphics card refused the encoder, so a software retry can work.

    The startup probe (`usable`) encodes three tiny frames and can pass while a real export does not: a loaded
    language model leaves a few megabytes free, enough for the probe list and not for a full render.
    """
    low = str(text or "").lower()
    return any(hint in low for hint in _GPU_FAILURE_HINTS)


def gpu_name() -> Optional[str]:
    """The NVIDIA card's name for display ("NVIDIA GeForce RTX 4060"), or None when there is none or no driver."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    name = (out.stdout or "").strip().splitlines()
    return name[0].strip() if out.returncode == 0 and name else None
