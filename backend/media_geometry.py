"""How big a video looks when played, not how it is stored.

Phones record landscape pixels and add a "rotate 90" flag; players and ffmpeg turn the picture before
showing it. Anything that lays things out on the frame (subtitles, pictures, titles, zooms) has to use the
turned size, or it draws for a 1920x1080 frame on a 1080x1920 picture. `display_size` is that one rule.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple


def display_rotation(stream: Dict[str, Any]) -> int:
    """Degrees (0, 90, 180, 270) the player turns this stream by, from its display-matrix or `rotate` tag."""
    degrees = None
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            degrees = side["rotation"]
    if degrees is None:
        degrees = (stream.get("tags") or {}).get("rotate")
    try:
        return int(round(float(degrees))) % 360 if degrees is not None else 0
    except (TypeError, ValueError):
        return 0


def display_size(stream: Dict[str, Any]) -> Tuple[int, int]:
    """(width, height) as shown: swapped when the stream is turned a quarter."""
    width, height = int(stream.get("width") or 0), int(stream.get("height") or 0)
    return (height, width) if display_rotation(stream) in (90, 270) else (width, height)
