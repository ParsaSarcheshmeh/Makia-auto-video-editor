"""A short, readable picture of a project for the model's prompt.

The whole project is far too big for a small model with an 8k context (a few hundred captions with word timings,
every field of every picture). `build()` writes only what edits need: how long the video is and which part is kept,
how many of each thing there are, and a few lines per list with short ids the model can name in a tool call.

The digest is a convenience, never the truth: a tool call that needs the full data asks the tool for it.
"""
from __future__ import annotations

from typing import Any, Dict, List

from . import ops


def _t(t: Any) -> str:
    try:
        return f"{float(t):.2f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return "?"


def build(project: Dict[str, Any], *, duration: float = 0.0, per_line: int = 12, zoom_lines: int = 30) -> str:
    """A compact text digest of the project (see the module note)."""
    d, lo, hi = ops.window(project, duration)
    edit = project.get("edit") or {}
    out: List[str] = []
    out.append(f"Video: {project.get('video') or '(none)'}")
    out.append(f"Length: {_t(d) or '?'} s. Kept part: {_t(lo)}-{_t(hi)} s (edit times are SOURCE seconds in this range).")
    out.append(f"Audio volume: {edit.get('volume', 1)}. Output: {edit.get('output') or {}}")
    zooms = [z for z in edit.get("zooms") or [] if isinstance(z, dict)]
    out.append(f"Zooms ({len(zooms)}):")
    for z in zooms[:zoom_lines]:
        scale = z.get("scale", 1.0 + float(z.get("amount", 0.4)))
        where = "" if float(z.get("fx", 0.5)) == 0.5 and float(z.get("fy", 0.5)) == 0.5 else f" frame {z.get('fx', 0.5)},{z.get('fy', 0.5)}"
        out.append(f"  - {_t(z.get('start'))}-{_t(z.get('end'))} s at {float(scale):.2f}x{where}")
    if len(zooms) > zoom_lines:
        out.append(f"  ... and {len(zooms) - zoom_lines} more")
    captions = [c for c in project.get("captions") or [] if isinstance(c, dict)]
    out.append(f"Captions ({len(captions)}):")
    for c in captions[:per_line]:
        out.append(f"  - {c.get('id')} [{_t(c.get('start'))}-{_t(c.get('end'))} s] {c.get('text', '')!r}")
    if len(captions) > per_line:
        out.append(f"  ... and {len(captions) - per_line} more (read_captions lists them)")
    overlays = [o for o in project.get("overlays") or [] if isinstance(o, dict)]
    out.append(f"Pictures ({len(overlays)}):")
    for o in overlays[:per_line]:
        out.append(f"  - {o.get('id')} {o.get('name') or ''} [{_t(o.get('start'))}-{_t(o.get('end'))} s] at {o.get('x')},{o.get('y')} "
                   f"scale {o.get('scale')} opacity {o.get('opacity', 1)} file {o.get('path')}")
    texts = [t for t in project.get("texts") or [] if isinstance(t, dict)]
    out.append(f"Titles ({len(texts)}):")
    for t in texts[:per_line]:
        out.append(f"  - {t.get('id')} [{_t(t.get('start'))}-{_t(t.get('end'))} s] {t.get('text', '')!r}")
    tracks = [t for t in project.get("tracks") or [] if isinstance(t, dict)]
    out.append(f"Sound tracks ({len(tracks)}):")
    for t in tracks[:per_line]:
        out.append(f"  - {t.get('id')} {t.get('kind')} {'MUTED ' if t.get('muted') else ''}{t.get('name') or ''} "
                   f"volume {t.get('volume')} file {t.get('path')}")
    preset = project.get("preset") or {}
    out.append(f"Subtitle style: {preset.get('id') or preset.get('name') or '(none)'} font {preset.get('font_size')}")
    return "\n".join(out)
