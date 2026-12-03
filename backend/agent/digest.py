"""A short, readable picture of a project for the model's prompt.

The whole project is far too big for a small model with an 8k context (a few hundred captions with word timings,
every field of every picture). `build()` writes only what edits need: how long the video is and which part is kept,
how many of each thing there are, and a few lines per list with short ids the model can name in a tool call.

The digest is a convenience, never the truth: a tool call that needs the full data asks the tool for it.
"""
from __future__ import annotations

from typing import Any, Dict, List

from . import ops

CAPTION_CHARS = 120


def _t(t: Any) -> str:
    try:
        return f"{float(t):.2f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return "?"


def short_text(value: Any, limit: int = CAPTION_CHARS) -> str:
    """One line of user text, capped: a few long captions would otherwise fill a small model's whole context."""
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: max(1, limit - 1)].rstrip() + "…"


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
    cuts = edit.get("cuts") or []
    if cuts:
        spans = [f"{_t(pair[0])}-{_t(pair[1])} s" for pair in cuts[:12]
                 if isinstance(pair, (list, tuple)) and len(pair) >= 2]
        out.append(f"Removed spans ({len(cuts)}): " + ", ".join(spans))
    ranges = [r for r in edit.get("fxRanges") or [] if isinstance(r, dict)]
    if ranges:
        out.append(f"Timed effects ({len(ranges)}):")
        for r in ranges[:8]:
            grade = r.get("look") or "none"
            strength = _t(r.get("lookStrength", 1))
            out.append(f"  - {r.get('id')} [{_t(r.get('start'))}-{_t(r.get('end'))} s] grade {grade}, strength {strength}")
    captions = [c for c in project.get("captions") or [] if isinstance(c, dict)]
    out.append(f"Captions ({len(captions)}):")
    for c in captions[:per_line]:
        out.append(f"  - {c.get('id')} [{_t(c.get('start'))}-{_t(c.get('end'))} s] {short_text(c.get('text'))!r}")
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
        out.append(f"  - {t.get('id')} [{_t(t.get('start'))}-{_t(t.get('end'))} s] {short_text(t.get('text'))!r}"
                   f" · {t.get('anim') or 'none'} animation · {t.get('color') or '#FFFFFF'}")
    tracks = [t for t in project.get("tracks") or [] if isinstance(t, dict)]
    out.append(f"Sound tracks ({len(tracks)}):")
    for t in tracks[:per_line]:
        out.append(f"  - {t.get('id')} {t.get('kind')} {'MUTED ' if t.get('muted') else ''}{t.get('name') or ''} "
                   f"volume {t.get('volume')} file {t.get('path')}")
    preset = project.get("preset") or {}
    out.append(f"Subtitle style: {preset.get('id') or preset.get('name') or '(none)'} font {preset.get('font_size')}")
    from compose import clip_length
    from .preview import clips_of

    clips = clips_of(project)
    if clips:
        out.append(f"Timeline clips ({len(clips)}):")
        for clip in clips[:12]:
            details = []
            if clip.get("look") not in (None, "", "none"):
                details.append(f"grade {clip['look']} at {clip['look_strength']:.0%}")
            transition = clip.get("transition") or {}
            if isinstance(transition, dict) and transition.get("type") not in (None, "", "none"):
                details.append(f"incoming transition {transition['type']}")
            if clip.get("curve"):
                details.append("speed ramp")
            if isinstance(clip.get("keyframes"), dict):
                animated = [name for name, keys in clip["keyframes"].items() if keys]
                if animated:
                    details.append("animated " + ", ".join(animated))
            suffix = " · " + " · ".join(details) if details else ""
            out.append(f"  {clip.get('id')} · {clip.get('kind', 'video')} · timeline start {_t(clip['start'])} s"
                       f" · duration {clip_length(clip):.3f} s{suffix}")
    return "\n".join(out)
