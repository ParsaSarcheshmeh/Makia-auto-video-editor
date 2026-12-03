"""Pure edits on a project dict: every change the agent can make, as a plain function.

Every function here takes the project and returns `(new_project, summary, changed)`:

    new_project  a deep copy with the change applied; the input is never modified, so the caller can throw the
                 result away or keep it, and a failed edit cannot leave a half-changed project behind;
    summary      one short sentence for the user ("Added a zoom from 10.0 s to 13.0 s");
    changed      a list of stable strings naming what moved ("zoom:0-1.2-3.9", "trim", "volume"). These are what
                 the verification compares against later, so the exact text matters: it is built the same way
                 every time and does not depend on the order edits were made in.

Times are seconds of the SOURCE video (the whole file), the same clock as the editor's timeline: captions,
overlays and zooms all use it. The trim (`edit.trimStart` / `edit.trimEnd`) says which part is kept, and zooms or
overlays that fall completely outside it are dropped by `set_trim`.

Raising `OpError` means "this edit cannot be made" (the message says why); the tool layer turns it into
`{"ok": false, "error": ...}` for the model to read and try again. The project's shape is the one
`auto.render.assemble_project` writes; unknown keys in it are copied untouched.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

from effects import BLEND_TRANSITIONS, CUT_TRANSITIONS, LOOKS
from compose import TILT_AXES, TILT_LIMIT


class OpError(ValueError):
    """The requested edit is not possible; the message is written for the model (and the user) to read."""


Result = Tuple[Dict[str, Any], str, List[str]]

ZOOM_MIN, ZOOM_MAX = 0.15, 3.0          # a zoom's scale; below 0.15 nothing recognisable is left
ZOOM_SHORTEST = 0.2                     # seconds; shorter zooms flash and read as a glitch
VOLUME_MIN, VOLUME_MAX = 0.0, 2.0
MUSIC_MIN = 0.02                        # the music mix fader: 2% to 200% of the track's own level
MUSIC_MAX = 2.0
OVERLAY_MIN = 0.2


# ─────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────
def _num(value: Any, what: str) -> float:
    try:
        n = float(value)
    except (TypeError, ValueError):
        raise OpError(f"{what} must be a number of seconds, got {value!r}")
    if n != n or n in (float("inf"), float("-inf")):
        raise OpError(f"{what} is not a real number")
    return n


def _r(x: float) -> float:
    return round(float(x), 3)


def _fmt(t: float) -> str:
    """A time as people say it: 10.0, 12.5, 3.25."""
    return f"{float(t):.2f}".rstrip("0").rstrip(".") if abs(float(t) - round(float(t))) > 1e-9 else f"{float(t):.1f}"


def _edit(p: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(p.get("edit"), dict):
        p["edit"] = {}
    return p["edit"]


def _list(p: Dict[str, Any], key: str) -> List[Any]:
    if not isinstance(p.get(key), list):
        p[key] = []
    return p[key]


def _trim(p: Dict[str, Any], duration: float = 0.0) -> Tuple[float, float]:
    """The kept part of the source as (start, end); an unset end means the whole file."""
    e = _edit(p)
    start = max(0.0, _num(e.get("trimStart", 0) or 0, "trim start"))
    end = _num(e.get("trimEnd", 0) or 0, "trim end")
    if end <= start:
        end = duration if duration > start else max(start + 0.1, duration or start + 1.0)
    return start, end


def window(p: Dict[str, Any], duration: float = 0.0) -> Tuple[float, float, float]:
    """The times the agent works in: `(duration, trimStart, trimEnd)`. Without a known duration the end stays as saved."""
    d = max(0.0, float(duration or 0.0))
    e = p.get("edit") or {}
    start = max(0.0, float(e.get("trimStart") or 0.0))
    end = float(e.get("trimEnd") or 0.0)
    if end <= start:
        end = d if d > start else (float(e.get("trimEnd") or 0.0) or start + 1e9)
    if d and end > d:
        end = d
    return d, start, end


def media_paths(p: Dict[str, Any]) -> List[str]:
    """List media paths consumed by the renderer."""
    paths = [p.get("video")]
    edit = p.get("edit")
    clips = edit.get("clips") if isinstance(edit, dict) else None
    for items in (p.get("overlays"), p.get("tracks"), clips):
        if isinstance(items, list):
            paths.extend(item.get("path") for item in items if isinstance(item, dict))
    return list(dict.fromkeys(str(path) for path in paths if path))


def resolve_file(raw: str, roots: Optional[List[str]] = None) -> Optional[str]:
    """The real file a path names, or None. A relative path is looked for under each root.

    The agent is only ever handed a path from the project or from the user, but the model may shorten it or
    repeat it with a different separator, so both forms are tried before giving up.
    """
    raw = str(raw or "").strip().strip("\"'")
    if not raw or "\x00" in raw:
        return None
    candidates = [Path(raw).expanduser()]
    if not candidates[0].is_absolute():
        candidates += [Path(r).expanduser() / raw for r in roots or []]
    for c in candidates:
        try:
            if c.is_file():
                return str(c.resolve())
        except OSError:
            continue
    return None


def _zoom_key(z: Dict[str, Any]) -> str:
    return f"zoom:{_r(z.get('start', 0))}-{_r(z.get('end', 0))}-{_r(z.get('amount', z.get('scale', 1.4)))}"


def _key_in(zooms: List[Dict[str, Any]], z: Dict[str, Any]) -> str:
    """The change key of a zoom as it reads in the final list ("zoom:10.0-13.0-0.4"), which is what verify.diff sees."""
    return _zoom_key(next(x for x in zooms if x is z))


def _sort_zooms(p: Dict[str, Any]) -> None:
    e = _edit(p)
    if isinstance(e.get("zooms"), list):
        e["zooms"] = sorted(e["zooms"], key=lambda z: (float(z.get("start", 0)), float(z.get("end", 0))))


def _same(a: Any, b: Any) -> bool:
    """Deep equality that treats 1 and 1.0 as the same (JSON round-trips turn floats into ints and back)."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-9
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _merged_cuts(cuts: Any, gap: float = 0.03) -> List[List[float]]:
    """Source-second cuts, sorted, overlapping and touching ones merged, malformed entries dropped.

    The renderer already treats two cuts a few milliseconds apart as one; storing them merged keeps the saved
    project honest: a pause found again on a second pass does not become a second entry, and the digest, the
    learning notes and the undo step all count it once.
    """
    clean: List[Tuple[float, float]] = []
    for pair in cuts if isinstance(cuts, list) else []:
        try:
            a, b = float(pair[0]), float(pair[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        a, b = min(a, b), max(a, b)
        if b - a >= gap:
            clean.append((a, b))
    clean.sort()
    merged: List[Tuple[float, float]] = []
    for a, b in clean:
        if merged and a <= merged[-1][1] + gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return [[round(a, 3), round(b, 3)] for a, b in merged]


def _diff_paths(before: Any, after: Any, prefix: str = "") -> List[str]:
    """Dotted paths of every leaf that differs between two JSON values ("edit.zooms", "overlays[2].x")."""
    if _same(before, after):
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        out: List[str] = []
        for k in sorted(set(before) | set(after), key=str):
            out += _diff_paths(before.get(k), after.get(k), f"{prefix}.{k}" if prefix else str(k))
        return out or [prefix]
    if isinstance(before, list) and isinstance(after, list):
        out = []
        for i in range(max(len(before), len(after))):
            x = before[i] if i < len(before) else None
            y = after[i] if i < len(after) else None
            out += _diff_paths(x, y, f"{prefix}[{i}]")
        return out
    return [prefix]


# ─────────────────────────────────────────────────────────────
# Zooms
# ─────────────────────────────────────────────────────────────
def _clean_zoom(amount: Any, scale: Any) -> Tuple[float, float]:
    """(amount, scale): the amount is how much bigger than 1x (0.4 = 1.4x). Either may be given; they agree."""
    if amount in (None, "") and scale in (None, ""):
        amount = 0.4
    if amount not in (None, ""):
        a = _num(amount, "zoom amount")
        s = 1.0 + a
    else:
        s = _num(scale, "zoom scale")
        a = s - 1.0
    if s < ZOOM_MIN:
        raise OpError(f"A zoom of {s:.2f}x would leave almost nothing on screen; the scale must be at least {ZOOM_MIN}x")
    s = min(s, ZOOM_MAX)
    return _r(s - 1.0), _r(s)


def add_zoom(p: Dict[str, Any], start: Any, end: Any, *, amount: Any = None, scale: Any = None,
             fx: Any = 0.5, fy: Any = 0.5, duration: float = 0.0) -> Result:
    """A punch-in from `start` to `end` that stays on the presenter's face (fx, fy are where in the frame to keep centred, 0..1).

    Zooms may not overlap: an overlapping one would have to guess which of the two keeps the scale. When the new
    zoom overlaps an existing one that starts at the same moment, that one is replaced, which is what "zoom 10 to
    13" means again after "zoom 10 to 12".
    """
    d, lo, hi = window(p, duration)
    a, b = _num(start, "zoom start"), _num(end, "zoom end")
    a, b = min(a, b), max(a, b)
    if d and (a < -0.01 or b > d + 0.01):
        raise OpError(f"The video is {_fmt(d)} s long; {_fmt(a)}-{_fmt(b)} s is outside it")
    if a < lo - 0.01 or b > hi + 0.01:
        raise OpError(f"Zooms go inside the kept part ({_fmt(lo)}-{_fmt(hi)} s); {_fmt(a)}-{_fmt(b)} s is outside the trim")
    if b - a < ZOOM_SHORTEST:
        raise OpError(f"A zoom from {_fmt(a)} to {_fmt(b)} is too short to see; it needs at least {ZOOM_SHORTEST} s")
    amt, sc = _clean_zoom(amount, scale)
    fx, fy = min(1.0, max(0.0, _num(fx if fx is not None else 0.5, "fx"))), min(1.0, max(0.0, _num(fy if fy is not None else 0.5, "fy")))
    p = copy.deepcopy(p)
    zooms = _list(_edit(p), "zooms")
    zooms[:] = [z for z in zooms if not (abs(float(z.get("start", 0)) - a) < 0.03 and abs(float(z.get("end", 0)) - b) < 0.03)]
    for z in zooms:
        if a < float(z.get("end", 0)) - 0.01 and b > float(z.get("start", 0)) + 0.01:
            raise OpError(f"Another zoom already covers {_fmt(z.get('start', 0))}-{_fmt(z.get('end', 0))} s. "
                          f"Scale that one, move it, or remove it first.")
    zoom: Dict[str, Any] = {"start": _r(a), "end": _r(b), "amount": amt, "scale": sc}
    if fx != 0.5 or fy != 0.5:
        zoom.update({"fx": _r(fx), "fy": _r(fy)})
    zooms.append(zoom)
    _sort_zooms(p)
    return p, f"Added a zoom from {_fmt(a)} s to {_fmt(b)} s ({sc:g}x).", [_key_in(zooms, zoom)]


def _find_zoom(p: Dict[str, Any], start: Any = None, end: Any = None, *, near: Any = None) -> Optional[Dict[str, Any]]:
    """The zoom that starts at `start` (and ends at `end` when given), or else the one covering `near`."""
    zooms = (p.get("edit") or {}).get("zooms") or []
    if start is not None:
        s = _num(start, "zoom start")
        hits = [z for z in zooms if abs(float(z.get("start", 0)) - s) < 0.05]
        if end is not None:
            e = _num(end, "zoom end")
            hits = [z for z in hits if abs(float(z.get("end", 0)) - e) < 0.05] or hits
        return hits[0] if hits else None
    if near is not None:
        t = _num(near, "time")
        hits = [z for z in zooms if float(z.get("start", 0)) <= t <= float(z.get("end", 0))]
        return hits[0] if hits else None
    return None


def remove_zoom(p: Dict[str, Any], *, start: Any = None, end: Any = None, near: Any = None) -> Result:
    """Remove the zoom at `start` (or the one playing at `near`)."""
    p = copy.deepcopy(p)
    zooms = _list(_edit(p), "zooms")
    z = _find_zoom(p, start, end, near=near)
    if z is None:
        raise OpError("No zoom starts there" if start is not None else "No zoom is playing at that time")
    zooms.remove(z)
    return p, f"Removed the zoom at {_fmt(z.get('start', 0))} s.", ["zoom_removed:" + _zoom_key(z)]


def scale_zooms(p: Dict[str, Any], factor: Any, *, start: Any = None, end: Any = None) -> Result:
    """Make every zoom (or the one at `start`, or those inside `start`-`end`) `factor` times as strong.

    Each zoom's amount above 1x is multiplied: 0.4 at factor 0.5 becomes 0.2 (1.2x). Frames stay where they were.
    """
    f = _num(factor, "factor")
    if f <= 0:
        raise OpError("The factor must be more than 0")
    if f > 6:
        raise OpError("A factor that big would not be a zoom any more")
    p = copy.deepcopy(p)
    zooms = _list(_edit(p), "zooms")
    if not zooms:
        raise OpError("There are no zooms to change")
    s = _num(start, "zoom start") if start is not None else None
    e = _num(end, "zoom end") if end is not None else None
    key_of: List[int] = []
    for i, z in enumerate(zooms):
        if s is not None and abs(float(z.get("start", 0)) - s) > 0.05:
            continue
        if s is not None and e is not None and abs(float(z.get("end", 0)) - e) > 0.05:
            continue
        amt = float(z.get("amount", float(z.get("scale", 1.4)) - 1.0))
        new = min(ZOOM_MAX - 1.0, max(0.02, amt * f))
        if abs(new - amt) < 1e-9:
            continue
        zooms[i] = {**z, "amount": _r(new), "scale": _r(1.0 + new)}
        key_of.append(i)
    if not key_of:
        raise OpError("Those zooms are already as strong as that allows")
    _sort_zooms(p)
    changed = [_key_in(zooms, zooms[i]) for i in key_of]
    return p, f"Scaled {len(changed)} zoom{'s' if len(changed) != 1 else ''} by {f:g}.", changed


# ─────────────────────────────────────────────────────────────
# Trim
# ─────────────────────────────────────────────────────────────
def media_url(path: str) -> str:
    """The URL the studio's media endpoint serves a file from (same shape auto/render.py writes)."""
    return "/api/media/stream?path=" + quote(path, safe="")


def _touches(item: Dict[str, Any], lo: float, hi: float) -> bool:
    return float(item.get("end", 0)) > lo + 0.01 and float(item.get("start", 0)) < hi - 0.01


def set_trim(p: Dict[str, Any], *, start: Any = None, end: Any = None, duration: float = 0.0) -> Result:
    """Keep only `start`-`end` of the source. Zooms and pictures that fall outside the new window are removed.

    A picture or zoom that straddles an edge is kept as it is in the project; the renderer already skips what lies
    past the trim, so clipping it here would only lose information if the trim is widened again later.
    """
    d, old_lo, old_hi = window(p, duration)
    lo = old_lo if start in (None, "") else _num(start, "trim start")
    hi = old_hi if end in (None, "") else _num(end, "trim end")
    if d:
        if lo < -0.01 or hi > d + 0.01:
            raise OpError(f"The video is {_fmt(d)} s long; {_fmt(lo)}-{_fmt(hi)} s is outside it")
    if hi - lo < 0.3:
        raise OpError("The kept part must be at least 0.3 s long")
    p = copy.deepcopy(p)
    e = _edit(p)
    e["trimStart"], e["trimEnd"] = _r(lo), _r(hi)
    changed = ["trim"]
    kept = [z for z in _list(e, "zooms") if _touches(z, lo, hi)]
    if len(kept) != len(e["zooms"]):
        e["zooms"] = kept
        changed.append(f"zooms_dropped:{len(kept)}")
    overlays = _list(p, "overlays")
    overl = [o for o in overlays if _touches(o, lo, hi)]
    if len(overl) != len(overlays):
        p["overlays"] = overl
        changed.append(f"overlays_dropped:{len(overl)}")
    return p, f"Kept {_fmt(lo)}-{_fmt(hi)} s ({_fmt(hi - lo)} s).", changed


# ─────────────────────────────────────────────────────────────
# Output and sound
# ─────────────────────────────────────────────────────────────
_RESOLUTIONS = ("source", "480p", "720p", "1080p", "1440p", "2160p", "4k", "vertical_1080", "vertical_720", "square")
_RESOLUTION_NUMBERS = {"480p": "480", "720p": "720", "1080p": "1080", "1440p": "1440", "2160p": "2160", "4k": "2160"}
_CANVAS_RESOLUTIONS = {"vertical_1080": ("9:16", "1080"), "vertical_720": ("9:16", "720"), "square": ("1:1", "1080")}
_FORMATS = ("mp4", "webm", "gif", "mp3", "wav")


def cut_range(p: Dict[str, Any], start: Any, end: Any, *, duration: float = 0.0) -> Result:
    """Remove a span using the editor's cut list, which keeps all dependent layers in sync at export."""
    from editor import _normalized_cuts

    a, b = (_r(_num(value, "cut time")) for value in (start, end))
    _, lo, hi = window(p, duration)
    if a < lo or b > hi or b - a < 0.05:
        raise OpError(f"Choose a cut of at least 0.05 s inside {_fmt(lo)}–{_fmt(hi)} s")
    edit = p.get("edit") or {}
    existing = edit.get("cuts") or []
    before, _ = _normalized_cuts(existing, lo, hi)
    after, removed = _normalized_cuts([*existing, [a, b]], lo, hi)
    if hi - lo - removed < 0.1:
        raise OpError("Keep at least 0.1 s of playable footage")
    if before == after:
        return p, "That span is already cut.", []
    p = copy.deepcopy(p)
    _edit(p)["cuts"] = [*existing, [a, b]]
    return p, f"Cut {_fmt(a)}–{_fmt(b)} s.", ["edit.cuts"]


def trim_dead_air(p: Dict[str, Any], ranges: Any, *, duration: float = 0.0) -> Result:
    """Add many pause cuts at once, the way `cut_range` adds one.

    `ranges` is a list of `[start, end]` pairs in source seconds, as found by the tool layer's scan of the
    subtitles or the sound. Pairs are clamped to the kept part and merged with the cuts already there, so a
    pause found twice is one cut. At least 0.1 s of footage must remain playable.
    """
    from editor import _normalized_cuts

    if not isinstance(ranges, list):
        raise OpError("Give the cuts as a list of [start, end] pairs")
    _, lo, hi = window(p, duration)
    pairs: List[List[float]] = []
    for pair in ranges:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise OpError("Every cut is a [start, end] pair")
        a, b = (_r(_num(value, "cut time")) for value in pair)
        a, b = max(a, lo), min(b, hi)
        if b - a >= 0.05:
            pairs.append([a, b])
    if not pairs:
        return p, "There was nothing to cut.", []
    edit = p.get("edit") or {}
    existing = edit.get("cuts") or []
    before = _merged_cuts(existing)
    after = _merged_cuts([*existing, *pairs])
    merged, removed = _normalized_cuts([*existing, *pairs], lo, hi)
    if hi - lo - removed < 0.1:
        raise OpError("Keep at least 0.1 s of playable footage")
    if after == before:
        return p, "That span is already cut.", []
    p = copy.deepcopy(p)
    _edit(p)["cuts"] = after
    seconds = sum(b - a for a, b in merged) - sum(b - a for a, b in _normalized_cuts(existing, lo, hi)[0])
    added = sum(1 for pair in after if pair not in before)
    return p, f"Cut {added} pause{'s' if added != 1 else ''}, {seconds:.2f} s shorter.", ["edit.cuts"]


def replace_project(p: Dict[str, Any], project: Any, *, duration: float = 0.0) -> Result:
    """Adopt a whole project built outside these ops, as one change (the `run_code` tool's result).

    The script has already made every edit; this only puts its result through the same door as any other change,
    so the project check and the proof of what moved still apply. A result equal to the current project is not a
    change and returns no keys, which keeps a script that did nothing from showing up as an edit.
    """
    if not isinstance(project, dict):
        raise OpError("The script must leave the project as a dict")
    for key in ("captions", "overlays", "texts", "tracks"):
        if not isinstance(project.get(key), list):
            raise OpError(f"The script's project has no '{key}' list. Start from the project it was given and change only what the edit needs.")
    if not isinstance(project.get("edit"), dict):
        raise OpError("The script's project has no 'edit' object. Start from the project it was given and change only what the edit needs.")
    if p.get("video") and project.get("video") != p.get("video"):
        raise OpError("A script cannot change the source video; only the edit can change.")
    changed = _diff_paths(p, project)
    if not changed:
        return copy.deepcopy(p), "The script changed nothing.", []
    return copy.deepcopy(project), f"The script changed {len(changed)} part{'s' if len(changed) != 1 else ''}.", changed


def set_output(p: Dict[str, Any], *, resolution: Any = None, fps: Any = None, quality: Any = None, format: Any = None) -> Result:
    """Change the render settings (resolution, frame rate, quality, file format). Unknown keys stay."""
    p = copy.deepcopy(p)
    e = _edit(p)
    out = e.get("output") if isinstance(e.get("output"), dict) else {}
    changed: List[str] = []
    if resolution not in (None, ""):
        r = str(resolution).strip().lower()
        if r not in _RESOLUTIONS:
            raise OpError(f"Resolution must be one of {', '.join(_RESOLUTIONS)}")
        if r in _CANVAS_RESOLUTIONS:
            ratio, number = _CANVAS_RESOLUTIONS[r]
            canvas = e.get("canvas") if isinstance(e.get("canvas"), dict) else {}
            out["resolution"] = number
            e["canvas"] = {**canvas, "ratio": ratio, "fit": canvas.get("fit") or "fit"}
            changed += ["output.resolution=" + number, "edit.canvas"]
        else:
            value = "source" if r == "source" else _RESOLUTION_NUMBERS.get(r, r)
            out["resolution"] = value
            changed.append(f"output.resolution={value}")
    if format not in (None, ""):
        f = str(format).strip().lower().lstrip(".")
        if f not in _FORMATS:
            raise OpError(f"Format must be one of {', '.join(_FORMATS)}")
        out["format"] = f
        changed.append(f"output.format={f}")
    if fps not in (None, ""):
        n = _num(fps, "frame rate")
        if n != 0 and not 12 <= n <= 120:
            raise OpError("Frame rate must be 0 (same as the source) or 12-120")
        out["fps"] = int(n)
        changed.append(f"output.fps={int(n)}")
    if quality not in (None, ""):
        q = str(quality).strip().lower()
        if q not in ("high", "medium", "small"):
            raise OpError("Quality must be high, medium or small")
        out["quality"] = q
        changed.append(f"output.quality={q}")
    if not changed:
        raise OpError("Nothing to change; give a resolution, format, frame rate or quality")
    e["output"] = out
    return p, "Render settings: " + ", ".join(c.replace("output.", "").replace("edit.", "").replace("=", " ") for c in changed) + ".", changed


def set_look(p: Dict[str, Any], *, look: Any = None, strength: Any = None) -> Result:
    """Give the whole picture one grade: a named studio look ("cinematic", "punch", "warm"), and how strong.

    `look` is one of `effects.LOOKS`' ids, or "none" to take the grade off. `strength` is 0.1-1: 1 is the look as the
    studio draws it, lower blends it back towards the original, so a small number warms the picture without the
    postcard. The grade covers every clip, which is what makes a finished video read as one piece.
    """
    p = copy.deepcopy(p)
    e = _edit(p)
    from effects import LOOKS as _LOOKS
    changed: List[str] = []
    if look not in (None, ""):
        name = str(look).strip().lower()
        if name not in _LOOKS:
            raise OpError(f"There is no look called '{look}'. Some are: " + ", ".join(k for k in _LOOKS if k != "none")[:200])
        e["look"] = name
        changed.append(f"look={name}")
    if strength not in (None, ""):
        n = _num(strength, "look strength")
        if not 0.05 <= n <= 1.0:
            raise OpError("Look strength must be 0.05-1")
        e["lookStrength"] = round(n, 2)
        changed.append(f"look_strength={round(n, 2)}")
    if not changed:
        raise OpError("Nothing to change; give a look or a strength")
    said = "Colour: " + ", ".join(("no grade" if c == "look=none" else c.replace("look_strength=", "at ").replace("look=", ""))
                                 for c in changed) + "."
    return p, said, changed


def add_grade_range(p: Dict[str, Any], look: str, start: Any, end: Any, *,
                    strength: Any = 1, duration: float = 0.0) -> Result:
    """Add a timeline effect for a timed color change without splitting the underlying clip."""
    name = str(look).strip().lower()
    if name not in LOOKS or name == "none":
        raise OpError("Choose a color grade for this range")
    level = _num(strength, "look strength")
    if not 0.05 <= level <= 1:
        raise OpError("Look strength must be 0.05-1")
    a, b = (_r(_num(value, "grade time")) for value in (start, end))
    _, lo, hi = window(p, duration)
    if a < lo or b > hi or b - a < 0.099999:
        raise OpError(f"Choose at least 0.1 seconds within the kept range {_fmt(lo)}–{_fmt(hi)} s")
    p = copy.deepcopy(p)
    ranges = _edit(p).setdefault("fxRanges", [])
    if len(ranges) >= 8:
        raise OpError("The timeline supports up to eight effect ranges")
    used = {item.get("id") for item in ranges if isinstance(item, dict)}
    index = 1
    while f"fx_agent_{index}" in used:
        index += 1
    ranges.append({"id": f"fx_agent_{index}", "name": f"{name.title()} grade", "start": a, "end": b,
                   "look": name, "lookStrength": level, "filters": {}})
    return p, f"Applied the {name} grade from {_fmt(a)} to {_fmt(b)} s.", ["edit.fxRanges"]


def update_grade_range(p: Dict[str, Any], range_id: str, *, look: Optional[str] = None,
                       strength: Any = None) -> Result:
    """Revise an effect's grade while preserving its timing, filters and other adjustments."""
    p = copy.deepcopy(p)
    ranges = _edit(p).get("fxRanges") or []
    item = next((r for r in ranges if isinstance(r, dict) and r.get("id") == range_id), None)
    if item is None:
        raise OpError("Choose a timed effect by its id from read_project")
    if look is None and strength is None:
        raise OpError("Provide a grade or strength to change")
    if look is not None:
        name = str(look).strip().lower()
        if name not in LOOKS:
            raise OpError("Choose a supported color grade")
        if item.get("name") == f"{str(item.get('look')).title()} grade":
            item["name"] = f"{name.title()} grade" if name != "none" else "Timed effect"
        item["look"] = name
    if strength is not None:
        level = _num(strength, "look strength")
        if not 0.05 <= level <= 1:
            raise OpError("Look strength must be 0.05-1")
        item["lookStrength"] = level
    return p, f"Updated the grade on {range_id}.", ["edit.fxRanges"]


def set_clip_look(p: Dict[str, Any], clip_id: str, look: str, strength: Any = 1) -> Result:
    """Set one shot's grade using the same preset and strength as the clip inspector."""
    name = str(look).strip().lower()
    if name not in LOOKS:
        raise OpError("Choose a supported color grade")
    level = _num(strength, "look strength")
    if not 0.05 <= level <= 1:
        raise OpError("Look strength must be 0.05-1")
    p = copy.deepcopy(p)
    clip = next((c for c in _edit(p).get("clips") or []
                 if isinstance(c, dict) and c.get("id") == clip_id), None)
    if clip is None or clip.get("kind", "video") not in ("video", "image", "freeze"):
        raise OpError("Choose a visual clip by its timeline id")
    clip.update(look=name, lookStrength=level)
    message = f"Cleared the clip grade on {clip_id}." if name == "none" else f"Set {clip_id} to the {name} grade at {level:.0%}."
    return p, message, ["edit.clips"]


def _music_index(p: Dict[str, Any], track_id: Any = None) -> Optional[int]:
    tracks = p.get("tracks") or []
    if track_id:
        for i, t in enumerate(tracks):
            if isinstance(t, dict) and t.get("id") == track_id:
                return i
        raise OpError(f"There is no sound track called '{track_id}'")
    for i, t in enumerate(tracks):
        if isinstance(t, dict) and t.get("kind") == "music":
            return i
    return None


def set_music(p: Dict[str, Any], path: str, *, roots: Optional[List[str]] = None, name: Any = None, volume: Any = None,
              start: Any = 0, track_id: Any = None, fade_in: Any = None, fade_out: Any = None) -> Result:
    """Put a music file on the music track (or on a new one when there is none yet), looping under the whole video.

    The audio path must be an existing file; the tool layer checks it against the folders the studio may read
    before calling this.
    """
    real = resolve_file(path, roots)
    if not real:
        raise OpError(f"No audio file at {path!r}")
    if Path(real).suffix.lower() not in (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus"):
        raise OpError(f"{Path(real).name} is not an audio file")
    p = copy.deepcopy(p)
    tracks = _list(p, "tracks")
    idx = _music_index(p, track_id)
    vol = None if volume in (None, "") else _num(volume, "music volume")
    if vol is not None and not MUSIC_MIN <= vol <= MUSIC_MAX:
        raise OpError(f"Music volume must be between {MUSIC_MIN} and {MUSIC_MAX}")
    current = tracks[idx] if idx is not None else {}
    used_ids = {t.get("id") for t in tracks if isinstance(t, dict) and t is not current}
    new_id = current.get("id") or "music_agent"
    suffix = 2
    while new_id in used_ids:
        new_id = f"music_agent_{suffix}"
        suffix += 1
    base = {
        "id": new_id, "name": str(name or Path(real).stem)[:80], "path": real, "url": media_url(real),
        "kind": "music", "start": _r(_num(start or 0, "music start")), "trimIn": 0, "duration": 0, "volume": 0.18 if vol is None else vol,
        "fadeIn": 1.5 if fade_in in (None, "") else _num(fade_in, "fade in"), "fadeOut": 3.0 if fade_out in (None, "") else _num(fade_out, "fade out"),
        "loop": True, "duck": True, "duckAmount": 0.6, "speed": 1, "muted": False,
    }
    if idx is None:
        tracks.append(base)
        idx = len(tracks) - 1
        summary = f"Added music '{base['name']}'."
    else:
        tr = tracks[idx]
        keep = {k: tr[k] for k in ("id", "start", "trimIn", "duration", "fadeIn", "fadeOut", "loop", "duck", "duckAmount") if k in tr}
        keep["start"] = base["start"] if start not in (None, "") else keep.get("start", 0)
        tracks[idx] = {**tr, **base, "start": keep["start"], "mediaDuration": tr.get("mediaDuration"),
                       "muted": bool(tr.get("muted", False))}
        summary = f"Replaced the music with '{base['name']}'."
    changed = [f"music:{real}"]
    if vol is not None:
        tracks[idx] = {**tracks[idx], "muted": False}
        changed.append(f"music_volume={vol:g}")
    return p, summary, changed


def mute_music(p: Dict[str, Any], *, muted: bool = True, track_id: Any = None) -> Result:
    """Silence (or bring back) the music without removing it."""
    p = copy.deepcopy(p)
    tracks = _list(p, "tracks")
    idx = _music_index(p, track_id)
    if idx is None:
        raise OpError("There is no music in this project")
    tracks[idx] = {**tracks[idx], "muted": bool(muted)}
    return p, ("Music muted." if muted else "Music brought back."), ["music_muted" if muted else "music_unmuted"]


def set_clip_speed_ramp(p: Dict[str, Any], clip_id: str, points: Any) -> Result:
    """Set a clip rate curve, ripple its track and resize the clip's motion keyframes."""
    from compose import clip_length, track_of
    from .preview import clips_of

    if not isinstance(points, list) or len(points) > 16:
        raise OpError("Provide up to 16 ramp points")
    curve = []
    previous = -1.0
    for point in points:
        if not isinstance(point, dict):
            raise OpError("Each ramp point needs at and speed")
        at = _num(point.get("at"), "clip progress")
        speed = _num(point.get("speed"), "speed multiplier")
        if not 0 <= at <= 1 or at <= previous or not 0.25 <= speed <= 4:
            raise OpError("Use increasing positions from 0 to 1 and speeds from 0.25x to 4x")
        curve.append({"at": at, "speed": speed})
        previous = at

    p = copy.deepcopy(p)
    clips = _edit(p).get("clips") or []
    clip = next((c for c in clips if isinstance(c, dict) and c.get("id") == clip_id), None)
    if clip is None or clip.get("kind", "video") != "video":
        raise OpError("Choose a video clip by its timeline id")
    source = next(c for c in clips_of(p) if c.get("id") == clip_id)
    before = clip_length(source)
    if before <= 0:
        raise OpError("The clip has no playable duration")
    after = clip_length({**source, "curve": curve})
    if curve:
        clip["curve"] = curve
    else:
        clip.pop("curve", None)
    finish = source["start"] + before
    for other in clips:
        if other is not clip and isinstance(other, dict) and track_of(other) == track_of(clip):
            start = _num(other.get("start", 0), "clip start")
            if start >= finish - 1e-6:
                other["start"] = start + after - before
    for keys in (clip.get("keyframes") or {}).values():
        for key in keys:
            key["t"] *= after / before
    return p, f"Updated the speed ramp on {clip_id}.", ["edit.clips"]


MOTION_RANGES = {"x": (-100, 200), "y": (-100, 200), "scale": (0.05, 8),
                 "rotation": (-360, 360), "opacity": (0, 1),
                 **{axis: (-TILT_LIMIT, TILT_LIMIT) for axis in TILT_AXES}}
MOTION_EASES = ("linear", "in", "out", "inout", "hold")


def set_clip_motion(p: Dict[str, Any], clip_id: str, property: str, points: Any) -> Result:
    """Replace one motion curve using seconds local to the clip after playback speed is applied."""
    from compose import clip_length
    from .preview import clips_of

    if property not in MOTION_RANGES:
        raise OpError("Choose a supported motion property")
    if not isinstance(points, list) or len(points) > 16:
        raise OpError("Provide up to 16 motion points")
    source = next((c for c in clips_of(p) if c.get("id") == clip_id), None)
    if source is None or source.get("kind", "video") not in ("video", "image"):
        raise OpError("Choose a video or image clip by its timeline id")
    duration = clip_length(source)
    low, high = MOTION_RANGES[property]
    keys = []
    previous = -1.0
    for point in points:
        if not isinstance(point, dict):
            raise OpError("Each motion point needs seconds and v")
        second = _num(point.get("seconds"), "clip time")
        value = _num(point.get("v"), property)
        ease = point.get("ease", "inout")
        if not 0 <= second <= duration or second <= previous:
            raise OpError(f"Use increasing times from 0 to {duration:.3f} seconds within the clip")
        if not low <= value <= high or ease not in MOTION_EASES:
            raise OpError(f"{property} must be from {low} to {high}, with a supported easing")
        keys.append({"t": second, "v": value, "ease": ease})
        previous = second
    p = copy.deepcopy(p)
    clip = next(c for c in _edit(p)["clips"] if isinstance(c, dict) and c.get("id") == clip_id)
    curves = dict(clip.get("keyframes") or {})
    if keys:
        curves[property] = keys
    else:
        curves.pop(property, None)
    if curves:
        clip["keyframes"] = curves
    else:
        clip.pop("keyframes", None)
    times = ", ".join(f"{key['t']:g}" for key in keys)
    summary = f"Updated {property} motion on {clip_id} at clip seconds {times}." if keys else f"Cleared {property} motion on {clip_id}."
    return p, summary, ["edit.clips"]


def set_clip_transition(p: Dict[str, Any], clip_id: str, kind: str, duration: Any = None) -> Result:
    """Set the transition into a main-track clip using the same cuts and effect IDs as the renderer."""
    from compose import clip_length, normalize
    from .preview import clips_of

    if kind not in CUT_TRANSITIONS and kind not in BLEND_TRANSITIONS:
        raise OpError("Choose a supported transition")
    if duration is not None and kind not in BLEND_TRANSITIONS:
        raise OpError("Only blending transitions support a custom duration")
    seconds = 0.6 if duration is None else _num(duration, "transition duration")
    if not 0.2 <= seconds <= 2.5:
        raise OpError("Transition duration must be from 0.2 to 2.5 seconds")
    clips = normalize(clips_of(p))
    index = next((i for i, clip in enumerate(clips) if clip.get("id") == clip_id), None)
    if index is None:
        raise OpError("Choose a main-track clip by its timeline id")
    if kind != "none":
        if index == 0:
            raise OpError("A transition needs a clip before this one")
        previous, current = clips[index - 1:index + 1]
        if abs(current["start"] - previous["start"] - clip_length(previous)) >= 0.02:
            raise OpError("The two clips must touch on the timeline")
        if kind in BLEND_TRANSITIONS and min(clip_length(previous), clip_length(current)) * 0.9 < 0.08:
            raise OpError("Both clips need enough footage to blend")
    p = copy.deepcopy(p)
    clip = next(c for c in _edit(p)["clips"] if isinstance(c, dict) and c.get("id") == clip_id)
    if kind == "none":
        clip.pop("transition", None)
        message = f"Cleared the transition into {clip_id}."
    else:
        clip["transition"] = {"type": kind, "duration": seconds}
        message = f"Set the {kind.replace('_', ' ')} transition into {clip_id}."
    return p, message, ["edit.clips"]


def set_speed(p: Dict[str, Any], speed: Any) -> Result:
    """Set whole-project playback speed while keeping edits in source-time coordinates."""
    rate = _num(speed, "playback speed")
    if not 0.25 <= rate <= 4:
        raise OpError("Playback speed must be from 0.25x to 4x")
    p = copy.deepcopy(p)
    _edit(p)["speed"] = _r(rate)
    return p, f"Playback speed set to {_r(rate):g}x.", ["edit.speed"]


def set_volume(p: Dict[str, Any], volume: Any) -> Result:
    """The video's own sound level: 0 = silent, 1 = as recorded, up to 2."""
    v = _num(volume, "volume")
    if not VOLUME_MIN <= v <= VOLUME_MAX:
        raise OpError(f"Volume must be between {VOLUME_MIN:g} and {VOLUME_MAX:g}")
    p = copy.deepcopy(p)
    _edit(p)["volume"] = _r(v)
    return p, f"Video sound set to {v:g} ({int(round(v * 100))}%).", [f"volume={_r(v)}"]


# ─────────────────────────────────────────────────────────────
# Pictures (overlays)
# ─────────────────────────────────────────────────────────────
def _overlay(p: Dict[str, Any], overlay_id: Any) -> int:
    for i, o in enumerate(p.get("overlays") or []):
        if isinstance(o, dict) and o.get("id") == overlay_id:
            return i
    raise OpError(f"There is no picture with id '{overlay_id}'")


def _position(value: Any, what: str) -> float:
    """A centre position as a percentage of the frame; rejects NaN and values that would put the item off-frame."""
    n = _num(value, what)
    if not 0 <= n <= 100:
        raise OpError(f"{what} is a position in % of the frame (0-100)")
    return _r(n)


def add_overlay(p: Dict[str, Any], path: str, *, roots: Optional[List[str]] = None, start: Any = 0, end: Any = None,
                x: Any = 50, y: Any = 50, scale: Any = 35, opacity: Any = 1.0, fade_in: Any = 0.3, fade_out: Any = 0.3,
                name: Any = None, push: Any = 0, duration: float = 0.0) -> Result:
    """A picture on top of the video from `start` to `end`; x, y are the centre in % of the frame, scale its width in %."""
    real = resolve_file(path, roots)
    if not real:
        raise OpError(f"No picture at {path!r}")
    if Path(real).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        raise OpError(f"{Path(real).name} is not a picture")
    d, lo, hi = window(p, duration)
    a = _num(start or 0, "picture start")
    b = _num(end, "picture end") if end not in (None, "") else hi
    a, b = min(a, b), max(a, b)
    if d and b > d + 0.01:
        raise OpError(f"The video is {_fmt(d)} s long; a picture cannot end at {_fmt(b)} s")
    if b - a < OVERLAY_MIN:
        raise OpError(f"Show the picture for at least {OVERLAY_MIN} s")
    sc = _num(scale, "scale")
    if not 1 <= sc <= 200:
        raise OpError("Scale is the picture's width in % of the frame (1-200)")
    op = _num(opacity, "opacity")
    if not 0 <= op <= 1:
        raise OpError("Opacity must be between 0 and 1")
    p = copy.deepcopy(p)
    overlays = _list(p, "overlays")
    used = {o.get("id") for o in overlays if isinstance(o, dict)}
    n = 1
    while f"img_agent_{n}" in used:
        n += 1
    px, py = _position(x, "x"), _position(y, "y")
    item = {"id": f"img_agent_{n}", "path": real, "url": media_url(real),
            "name": str(name or Path(real).stem)[:80], "start": _r(a), "end": _r(b), "x": px, "y": py, "scale": _r(sc),
            "opacity": _r(op), "fadeIn": _r(_num(fade_in, "fade in")), "fadeOut": _r(_num(fade_out, "fade out"))}
    if push not in (None, "", 0):
        item["push"] = _r(_num(push, "push"))
    overlays.append(item)
    return p, f"Added the picture '{item['name']}' from {_fmt(a)} s to {_fmt(b)} s.", [f"overlay:{item['id']}"]


def move_overlay(p: Dict[str, Any], overlay_id: Any, *, x: Any = None, y: Any = None, scale: Any = None,
                 start: Any = None, end: Any = None, opacity: Any = None) -> Result:
    """Move, resize or retime a picture; only the fields given change."""
    p = copy.deepcopy(p)
    i = _overlay(p, overlay_id)
    o = dict(p["overlays"][i])
    changed: List[str] = []
    for key, val, lim in (("x", x, (0, 100)), ("y", y, (0, 100))):
        if val in (None, ""):
            continue
        n = _num(val, key)
        if not lim[0] <= n <= lim[1]:
            raise OpError(f"{key} is a position in % of the frame ({lim[0]}-{lim[1]})")
        o[key] = _r(n)
        changed.append(f"{overlay_id}.{key}")
    if scale not in (None, ""):
        n = _num(scale, "scale")
        if not 1 <= n <= 200:
            raise OpError("Scale is the picture's width in % of the frame (1-200)")
        o["scale"] = _r(n)
        changed.append(f"{overlay_id}.scale")
    if opacity not in (None, ""):
        n = _num(opacity, "opacity")
        if not 0 <= n <= 1:
            raise OpError("Opacity must be between 0 and 1")
        o["opacity"] = _r(n)
        changed.append(f"{overlay_id}.opacity")
    if start not in (None, ""):
        o["start"] = _r(_num(start, "start"))
        changed.append(f"{overlay_id}.start")
    if end not in (None, ""):
        o["end"] = _r(_num(end, "end"))
        changed.append(f"{overlay_id}.end")
    if float(o.get("end", 0)) - float(o.get("start", 0)) < OVERLAY_MIN:
        raise OpError(f"Show the picture for at least {OVERLAY_MIN} s")
    if not changed:
        raise OpError("Nothing to move; give x, y, scale, opacity, start or end")
    p["overlays"][i] = o
    return p, f"Moved the picture '{o.get('name') or overlay_id}'.", [f"overlay_moved:{overlay_id}"]


def remove_overlay(p: Dict[str, Any], overlay_id: Any) -> Result:
    p = copy.deepcopy(p)
    i = _overlay(p, overlay_id)
    o = p["overlays"].pop(i)
    return p, f"Removed the picture '{o.get('name') or overlay_id}'.", [f"overlay_removed:{overlay_id}"]


# ─────────────────────────────────────────────────────────────
# Titles
# ─────────────────────────────────────────────────────────────
TITLE_ANIMATIONS = ("none", "fade", "pop", "slide_up", "slide_down", "zoom", "spin", "blink", "typewriter")


def _title_text(text: Any) -> str:
    msg = " ".join(str(text or "").split())
    if not msg:
        raise OpError("The title needs some words")
    if len(msg) > 200:
        raise OpError("That title is too long (200 characters at most)")
    return msg


def _title_color(color: Any) -> str:
    col = str(color or "#FFFFFF").strip().lstrip("#").upper()
    if len(col) != 6 or any(c not in "0123456789ABCDEF" for c in col):
        raise OpError("Colour must be six hex digits, like #FFFFFF or #111111")
    col = "#" + col
    return col


def add_text(p: Dict[str, Any], text: str, *, start: Any = 0, end: Any = None, x: Any = 50, y: Any = 18,
             size: Any = 8, color: Any = "#FFFFFF", anim: str = "none", duration: float = 0.0) -> Result:
    """A title on screen from `start` (to `end`, or to the end of the kept part).

    `size` is the editor's own unit: the text's height in % of the frame (2-24 is the range the Layers slider offers,
    the default 8 is a headline). `color` is written back as `#RRGGBB`, the form the player paints and the exporter
    reads, so a title made here looks the same in the studio as in the finished file.
    """
    msg = _title_text(text)
    d, lo, hi = window(p, duration)
    a = _num(start or 0, "title start")
    b = _num(end, "title end") if end not in (None, "") else hi
    a, b = min(a, b), max(a, b)
    if b - a < 0.3:
        raise OpError("Show the title for at least 0.3 s")
    if d and b > d + 0.01:
        raise OpError(f"The video is {_fmt(d)} s long; a title cannot end at {_fmt(b)} s")
    col = _title_color(color)
    if anim not in TITLE_ANIMATIONS:
        raise OpError("Choose a supported title animation")
    p = copy.deepcopy(p)
    texts = _list(p, "texts")
    used = {t.get("id") for t in texts if isinstance(t, dict)}
    n = 1
    while f"text_agent_{n}" in used:
        n += 1
    px, py = _position(x, "x"), _position(y, "y")
    item = {"id": f"text_agent_{n}", "text": msg, "start": _r(a), "end": _r(b), "x": px, "y": py,
            "size": _r(min(24.0, max(2.0, _num(size, "size")))), "color": col, "bold": True, "anim": anim}
    fields = ("text", "start", "end", "x", "y", "size", "color", "bold", "anim")
    if any(isinstance(existing, dict) and all(_same(existing.get(k), item[k]) for k in fields)
           for existing in texts):
        return p, f"The title '{msg}' is already present at those times.", []
    texts.append(item)
    return p, f"Added the title '{msg}' from {_fmt(a)} s to {_fmt(b)} s.", [f"text:{item['id']}"]


def update_title(p: Dict[str, Any], title_id: str, *, text: Optional[str] = None,
                 color: Optional[str] = None, anim: Optional[str] = None) -> Result:
    """Revise the visible content of one title, keeping its timing and placement."""
    if text is None and color is None and anim is None:
        raise OpError("Give new wording, color or animation")
    p = copy.deepcopy(p)
    title = next((t for t in p.get("texts") or [] if isinstance(t, dict) and t.get("id") == title_id), None)
    if title is None:
        raise OpError("Choose a title by its id from read_project")
    if text is not None:
        title["text"] = _title_text(text)
    if color is not None:
        title["color"] = _title_color(color)
    if anim is not None:
        if anim not in TITLE_ANIMATIONS:
            raise OpError("Choose a supported title animation")
        title["anim"] = anim
    return p, f"Updated the title '{title.get('text', '')}'.", [f"text_moved:{title_id}"]


# ─────────────────────────────────────────────────────────────
# Captions
# ─────────────────────────────────────────────────────────────
def _caption(p: Dict[str, Any], caption_id: Any) -> int:
    for i, c in enumerate(p.get("captions") or []):
        if isinstance(c, dict) and c.get("id") == caption_id:
            return i
    raise OpError(f"There is no caption with id '{caption_id}'")


def _split_words(words: List[Dict[str, Any]], text: str, start: float, end: float) -> List[Dict[str, Any]]:
    """Word timings spread evenly over the caption, so the karaoke highlight still works after an edit."""
    tokens = text.split()
    if not tokens or end <= start:
        return []
    step = (end - start) / len(tokens)
    return [{"id": f"w{k + 1}", "text": tok, "start": _r(start + k * step), "end": _r(start + (k + 1) * step)} for k, tok in enumerate(tokens)]


def update_caption(p: Dict[str, Any], caption_id: Any, *, text: Any = None, start: Any = None, end: Any = None,
                   replace_words: Any = 0) -> Result:
    """Change a caption's words and/or times.

    A caption with per-word timings (made by the transcriber or by highlighting) would otherwise show the old words
    while the subtitle bar says new ones, so its words are refused unless `replace_words` is set: then the word
    timings are spread evenly over the new text (the highlight of the selected words is lost with it).
    """
    if text in (None, "") and start in (None, "") and end in (None, ""):
        raise OpError("Nothing to change; give new text or new times")
    p = copy.deepcopy(p)
    i = _caption(p, caption_id)
    c = dict(p["captions"][i])
    old_start = float(c.get("start", 0) or 0)
    old_end = float(c.get("end", 0) or 0)
    retimed = False
    if text not in (None, ""):
        msg = " ".join(str(text).split())
        if not msg:
            raise OpError("The caption would be empty; remove it instead")
        if c.get("words") and not replace_words:
            raise OpError(f"Caption '{caption_id}' has word-by-word timings; changing its text needs replace_words=1 "
                          f"(the words will be re-timed evenly and the old highlight is lost)")
        c["text"] = msg
        if c.get("words") and replace_words:
            s = float(start) if start not in (None, "") else float(c.get("start", 0))
            e = float(end) if end not in (None, "") else float(c.get("end", 0))
            c["words"] = _split_words(c["words"], msg, s, e)
    if start not in (None, ""):
        c["start"] = _r(_num(start, "caption start"))
    if end not in (None, ""):
        c["end"] = _r(_num(end, "caption end"))
    if float(c.get("end", 0)) - float(c.get("start", 0)) < 0.05:
        raise OpError("A caption must last at least 0.05 s")
    # Moving a caption without moving its words would leave the karaoke highlight on the old seconds. A manual
    # retime scales the word times with the caption; a text rewrite already spread fresh word times above.
    if c.get("words") and not (text not in (None, "") and replace_words):
        new_start, new_end = float(c.get("start", 0) or 0), float(c.get("end", 0) or 0)
        if old_end - old_start > 0.05 and abs(new_start - old_start) + abs(new_end - old_end) > 1e-9:
            scale = (new_end - new_start) / (old_end - old_start)
            moved = []
            for word in c["words"]:
                if not isinstance(word, dict):
                    continue
                try:
                    wa, wb = float(word.get("start")), float(word.get("end"))
                except (TypeError, ValueError):
                    moved.append(word)
                    continue
                if not (math.isfinite(wa) and math.isfinite(wb)):
                    moved.append(word)
                    continue
                a = min(new_end, max(new_start, new_start + (wa - old_start) * scale))
                b = min(new_end, max(a, new_start + (wb - old_start) * scale))
                moved.append({**word, "start": _r(a), "end": _r(b)})
            c["words"] = moved
            retimed = True
    p["captions"][i] = c
    fields = [k for k, v in (("text", text), ("start", start), ("end", end)) if v not in (None, "")]
    keys = [f"caption:{caption_id}:{f}" for f in fields]
    if (text not in (None, "") and c.get("words") and replace_words) or retimed:
        keys.append(f"caption:{caption_id}:words")
    return p, f"Updated caption '{caption_id}' ({', '.join(fields)}).", keys


def set_captions(p: Dict[str, Any], captions: Any, *, duration: float = 0.0) -> Result:
    """Replace the project's subtitles with a transcript's captions.

    The transcription is the source of truth here: each caption keeps its id, times, text and per-word timings, so
    the word highlight and the caption styling keep working. Malformed or empty captions are dropped; at least one
    has to survive, because "transcribed nothing" must not silently erase subtitles the user had.
    """
    if not isinstance(captions, list) or not captions:
        raise OpError("The transcription returned no captions")
    cleaned: List[Dict[str, Any]] = []
    used_ids: set = set()
    for n, raw in enumerate(captions, 1):
        if not isinstance(raw, dict):
            continue
        text = " ".join(str(raw.get("text") or "").split())
        if not text:
            continue
        try:
            a, b = float(raw.get("start")), float(raw.get("end"))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(a) and math.isfinite(b)) or b - a < 0.05:
            continue
        item = copy.deepcopy(raw)
        base_id = str(raw.get("id") or f"cap_agent_{n}")
        item_id, suffix = base_id, 2
        while item_id in used_ids:                       # duplicate ids collapse keyed lists and hide one caption
            item_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(item_id)
        item["id"] = item_id
        item["start"], item["end"], item["text"] = _r(a), _r(b), text
        words = raw.get("words")
        if isinstance(words, list):
            kept = []
            for w in words:
                if not isinstance(w, dict) or not str(w.get("text") or "").strip():
                    continue
                try:
                    wa, wb = float(w.get("start")), float(w.get("end"))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(wa) and math.isfinite(wb) and wb > wa:
                    kept.append({**w, "text": str(w.get("text")).strip(), "start": _r(wa), "end": _r(wb)})
            if kept:
                item["words"] = kept
            else:
                item.pop("words", None)
        cleaned.append(item)
    if not cleaned:
        raise OpError("The transcription returned no usable captions")
    p = copy.deepcopy(p)
    old_items = [c for c in p.get("captions") or [] if isinstance(c, dict)]
    old_by_id = {str(c.get("id")): c for c in old_items}
    old_ids = [str(c.get("id")) for c in old_items]
    new_ids = [c["id"] for c in cleaned]
    had = len(old_ids)
    p["captions"] = cleaned
    said = f"Added {len(cleaned)} captions" + (f", replacing {had}" if had else "") + "."
    keys = [f"caption:{c['id']}" for c in cleaned
            if c["id"] not in old_by_id or not _same(old_by_id[c["id"]], c)]
    if old_ids != new_ids and len(old_ids) == len(new_ids) and set(old_ids) == set(new_ids):
        keys.append("caption_order")                    # same captions, new reading order: a real change
    return p, said, keys


def set_caption_style(p: Dict[str, Any], *, style_id: Any = None, preset: Any = None, font_size: Any = None,
                      position: Any = None) -> Result:
    """Change how the subtitles look: another studio style (`preset` with its id), or this style's font size and vertical position.

    `preset` is the studio's style object; when only an id is given the preset manager supplies the style.
    """
    p = copy.deepcopy(p)
    changed: List[str] = []
    if preset is not None:
        if not isinstance(preset, dict):
            raise OpError("The style must be an object")
        p["preset"] = copy.deepcopy(preset)
        changed.append(f"style={preset.get('id') or preset.get('name')}")
    elif style_id not in (None, ""):
        from preset_manager import PresetManager
        styles = PresetManager().get_all_presets()
        found = next((s for s in styles if s.get("id") == style_id), None)
        if not found:
            names = ", ".join(s.get("id", "") for s in styles[:12])
            raise OpError(f"No style called '{style_id}'. Some are: {names}")
        p["preset"] = copy.deepcopy(found)
        changed.append(f"style={style_id}")
    if font_size not in (None, "") or position not in (None, ""):
        if not isinstance(p.get("preset"), dict):
            raise OpError("This project has no subtitle style to adjust")
        pre = dict(p["preset"])
        if font_size not in (None, ""):
            n = _num(font_size, "font size")
            if not 20 <= n <= 200:
                raise OpError("Font size must be 20-200")
            pre["font_size"] = int(n)
            pre["important_font_size"] = int(n * 1.4 + 0.5)
            changed.append(f"font_size={int(n)}")
        if position not in (None, ""):
            pos = str(position).strip().lower()
            if pos not in ("bottom", "lower", "middle", "top"):
                raise OpError("Position must be bottom, lower, middle or top")
            pre["position"] = "bottom" if pos in ("bottom", "lower") else pos
            changed.append(f"position={pre['position']}")
        p["preset"] = pre
    if not changed:
        raise OpError("Nothing to change; give a style, a font size or a position")
    return p, "Changed the subtitle look.", changed


# ─────────────────────────────────────────────────────────────
# A whole principle at once (the phrasebook turns words into these)
# ─────────────────────────────────────────────────────────────
def apply_principle(p: Dict[str, Any], ops: List[Dict[str, Any]], *, roots: Optional[List[str]] = None,
                    duration: float = 0.0) -> Result:
    """Apply a list of op dicts one after another (`{"op": "add_zoom", "args": {...}}`).

    Stops at the first op that cannot be made and says which one it was; nothing is applied then (the input is
    untouched and the caller keeps its own copy). The summaries are joined, and `changed` lists the last state of
    every key any op touched.
    """
    if not isinstance(ops, list) or not ops:
        raise OpError("No changes to apply")
    current = copy.deepcopy(p)
    summaries: List[str] = []
    keys: List[str] = []
    for n, op in enumerate(ops, 1):
        if not isinstance(op, dict) or "op" not in op:
            raise OpError(f"Change {n} is not an operation")
        name = str(op["op"])
        fn = OPS.get(name)
        if fn is None:
            raise OpError(f"Unknown operation '{name}'")
        args = dict(op.get("args") or {})
        if name in ("add_overlay", "set_music"):
            args.setdefault("roots", roots)
        if name in ("add_zoom", "add_overlay", "add_text", "set_trim", "add_grade_range"):
            args.setdefault("duration", duration)
        try:
            current, summary, changed = fn(current, **args)
        except OpError as exc:
            raise OpError(f"Change {n} ({name}): {exc}")
        except TypeError as exc:
            raise OpError(f"Change {n} ({name}) was given the wrong fields: {exc}")
        summaries.append(summary)
        keys = [k for k in keys if k not in changed] + changed
    return current, " ".join(summaries), keys


def api_listing() -> str:
    """A compact catalog of the edit functions for the model: name, signature, first docstring line.

    `run_code` scripts and the `read_api` tool use this instead of introspecting the module. Introspection of a
    module's internals can hand back `__future__._Feature` objects, whose source does not exist, and a small model
    reading a traceback has wasted its turn. This listing is exactly the callable surface scripts should use.
    """
    import inspect

    lines: List[str] = []
    for name in sorted(OPS):
        fn = OPS[name]
        try:
            signature = str(inspect.signature(fn))
        except (TypeError, ValueError):
            signature = "(...)"
        doc = (inspect.getdoc(fn) or "").split("\n")[0]
        lines.append(f"{name}{signature} — {doc}")
    return "\n".join(lines)


# The op name → function table the tool layer and the phrasebook both use. Every entry takes (project, **args).
OPS: Dict[str, Callable[..., Result]] = {
    "add_zoom": add_zoom, "remove_zoom": remove_zoom, "scale_zooms": scale_zooms, "set_trim": set_trim, "cut_range": cut_range,
    "trim_dead_air": trim_dead_air,
    "set_output": set_output, "add_overlay": add_overlay, "move_overlay": move_overlay, "remove_overlay": remove_overlay,
    "add_text": add_text, "update_title": update_title, "update_caption": update_caption, "set_captions": set_captions, "set_caption_style": set_caption_style,
    "set_music": set_music, "mute_music": mute_music, "set_volume": set_volume, "set_speed": set_speed, "set_clip_speed_ramp": set_clip_speed_ramp,
    "set_clip_transition": set_clip_transition, "set_clip_motion": set_clip_motion, "set_clip_look": set_clip_look, "add_grade_range": add_grade_range, "update_grade_range": update_grade_range, "set_look": set_look,
}
