"""Pull still frames out of a video for the vision models.

Vision models read pictures, not video, so a clip is represented by a handful
of frames. Frames are cut with a fast keyframe seek (`-ss` before `-i`),
shrunk so the longest side is `max_side` pixels (small models are faster and
no less accurate at ~448 px) and returned as JPEG bytes, ready to be embedded
in a chat request.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional


def grab(video: Path, at: float, max_side: int = 448, quality: int = 4) -> Optional[bytes]:
    """One JPEG frame at `at` seconds, or None if ffmpeg could not read it."""
    scale = f"scale='if(gt(iw,ih),{max_side},-2)':'if(gt(iw,ih),-2,{max_side})'"
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, at):.3f}", "-i", str(video), "-frames:v", "1",
         "-vf", scale, "-q:v", str(quality), "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
        capture_output=True, timeout=60,
    )
    return proc.stdout if proc.returncode == 0 and proc.stdout else None


def sample_times(duration: float, count: int, scenes: Optional[List[float]] = None) -> List[float]:
    """Moments worth looking at: evenly spread, nudged onto scene starts.

    Evenly spaced frames miss short scenes, so when scene cuts are known the
    spread is snapped to the nearest scene start (plus a beat after it, so the
    frame shows the new shot, not the transition).
    """
    count = max(1, min(count, 24))
    if duration <= 0:
        return [0.0]
    base = [duration * (i + 0.5) / count for i in range(count)]
    if not scenes:
        return [round(t, 2) for t in base]
    starts = sorted({round(s + 0.3, 2) for s in scenes if 0 <= s < duration - 0.5} | {0.2})
    snapped = []
    for t in base:
        nearest = min(starts, key=lambda s: abs(s - t))
        snapped.append(nearest if abs(nearest - t) < duration / count * 0.6 else t)
    return sorted({round(t, 2) for t in snapped})
