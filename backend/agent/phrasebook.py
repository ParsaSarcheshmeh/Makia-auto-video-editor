"""Turning "punchy hook" into concrete edits.

A principle is a named editing idea a person asks for in a few words ("more zooms", "less is more").
`ops_for()` reads the project, finds where the words would apply (the first lines of speech, the moments where
someone says the thing being shown), and returns a list of `{"op": ..., "args": ...}` dicts that `ops.apply_principle`
runs one after another. Every op in the list is a normal op, so each is checked the same way a single tool call is.

Times in the returned args are source seconds inside the kept part.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from . import ops

PRINCIPLES: Dict[str, Dict[str, str]] = {
    "punchy hook": {"label": "Punchy hook",
                    "hint": "Zooms in on the first sentence instead of a flat opening, so the face fills the frame at the start."},
    "more zooms": {"label": "More zooms",
                   "hint": "Adds a zoom on each stretch of speech that has none, keeping the presenter on camera."},
    "less zooms": {"label": "Fewer zooms",
                   "hint": "Removes the shortest zooms and weakens the rest, so the picture moves less."},
    "less is more": {"label": "Less is more",
                     "hint": "Removes the shortest zooms, weakens the rest and takes music down a little: nothing busy."},
    "rule of thirds": {"label": "Rule of thirds",
                       "hint": "Moves zooms onto the left or right third instead of cutting dead centre."},
    "breathing room": {"label": "Breathing room",
                       "hint": "A little longer zoom, a softer one, and music lower: less crowded on screen."},
    "slow down": {"label": "Slow down",
                  "hint": "Longer, gentler zooms that ramp in and out, and the music a shade quieter."},
    "emphasis": {"label": "Emphasis",
                 "hint": "A short, strong zoom on what is being shown (a picture or title) so the eye follows."},
}
ALIASES = {"hook": "punchy hook", "add zooms": "more zooms", "zoom more": "more zooms", "fewer zooms": "less zooms",
           "minimal": "less is more", "clean": "less is more", "calm": "breathing room", "slower": "slow down",
           "slower zooms": "slow down", "thirds": "rule of thirds", "highlight": "emphasis", "punchy": "punchy hook",
           "energetic": "more zooms"}


def name_of(principle: str) -> Optional[str]:
    """The principle a phrase names ("hook" -> "punchy hook"), or None."""
    text = " ".join(str(principle or "").lower().split())
    if text in PRINCIPLES:
        return text
    return ALIASES.get(text)


def _window(project: Dict[str, Any], duration: float) -> Tuple[float, float]:
    _d, lo, hi = ops.window(project, duration)
    return lo, hi


SPEECH_GAP = 0.35        # a pause this long or longer is where one stretch of speech ends and the next begins


def _speech_blocks(project: Dict[str, Any], lo: float, hi: float) -> List[Tuple[float, float]]:
    """Stretches of kept time with speech in them: one per sentence, wholly silent parts dropped.

    Caption lines are joined into one stretch when the pause between them is shorter than SPEECH_GAP, so the word
    gaps inside a sentence (usually hundredths of a second) never split it, while a real breath does. That matters
    because "more zooms" adds one zoom per stretch: without the join a word-level caption file would ask for
    hundreds of zooms.
    """
    bars = sorted((max(lo, float(c.get("start", 0))), min(hi, float(c.get("end", 0))))
                  for c in project.get("captions") or [] if isinstance(c, dict))
    bars = [(a, b) for a, b in bars if b - a > 0.05]
    blocks: List[List[float]] = []
    for a, b in bars:
        if blocks and a - blocks[-1][1] < SPEECH_GAP:
            blocks[-1][1] = max(blocks[-1][1], b)
        else:
            blocks.append([a, b])
    return [(a, b) for a, b in blocks]


def _zooms(project: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [z for z in (project.get("edit") or {}).get("zooms") or [] if isinstance(z, dict)]


def _covered(z: Dict[str, Any], a: float, b: float) -> bool:
    return float(z.get("start", 0)) < b - 0.05 and float(z.get("end", 0)) > a + 0.05


def ops_for(principle: str, project: Dict[str, Any], *, duration: float = 0.0) -> List[Dict[str, Any]]:
    """The op list a principle means for this project. Raises `ops.OpError` when it has nothing to change."""
    name = name_of(principle)
    if not name:
        known = ", ".join(PRINCIPLES)
        raise ops.OpError(f"I do not know the principle '{principle}'. Known ones: {known}")
    lo, hi = _window(project, duration)
    zooms = _zooms(project)
    blocks = _speech_blocks(project, lo, hi)
    out: List[Dict[str, Any]] = []
    # Every span that is already spoken for: the project's zooms plus the ones this plan has asked for so far, so
    # two stretches one after another never end up with overlapping zooms (add_zoom refuses those).
    taken: List[Tuple[float, float]] = [(float(z.get("start", 0)), float(z.get("end", 0))) for z in zooms]

    def room(a: float, b: float) -> Tuple[float, float]:
        """The free stretch around `a`-`b`: the kept part sealed by the nearest zoom on each side.

        A zoom sitting right across `a`-`b` leaves no room at all, which is how a planned zoom lands only in the
        silence-safe space between two others.
        """
        left, right = lo, hi
        for zs, ze in taken:
            if ze <= a + 0.02:
                left = max(left, ze)
            elif zs >= b - 0.02:
                right = min(right, zs)
            else:
                return a, b
        return left, right

    def zoom(a: float, b: float, amount: float, fx: float = 0.5, fy: float = 0.5) -> Optional[Dict[str, Any]]:
        """The op that punches in around `a`-`b`, fitted between its neighbours; None when it would be a flash.

        The zoom aims for 2.2-6 s, is cut down to whatever space is free, and stays centred on the words it is
        there for; it starts and ends on whole hundredths of a second like every other edit.
        """
        a, b = max(lo, a), min(hi, b)
        left, right = room(a, b)
        inner = min(max(2.2, min(6.0, b - a)), max(0.0, right - left))
        if inner < ops.ZOOM_SHORTEST:
            return None
        mid = min(max((a + b) / 2, left + inner / 2), right - inner / 2)
        start, end = round(mid - inner / 2, 2), round(mid + inner / 2, 2)
        taken.append((start, end))
        return {"op": "add_zoom", "args": {"start": start, "end": end, "amount": amount, "fx": fx, "fy": fy}}

    if name == "punchy hook":
        first = blocks[0] if blocks else (lo, min(hi, lo + 3.0))
        a, b = first[0], min(first[1], first[0] + 6.0)
        if any(_covered(z, a, b) for z in zooms):
            raise ops.OpError("The opening already has a zoom")
        opening = zoom(a, b, 0.5, 0.5, 0.45)
        if opening is None:
            raise ops.OpError("There is no room for a zoom on the opening sentence")
        out.append(opening)
    elif name == "more zooms":
        for a, b in blocks:
            if any(_covered(z, a, b) for z in zooms):
                continue                      # this stretch of speech is already zoomed
            plan = zoom(a, b, 0.35)
            if plan:
                out.append(plan)
        if not out:
            raise ops.OpError("Every stretch of speech already has a zoom")
    elif name in ("less zooms", "less is more"):
        inside = [z for z in zooms if _covered(z, lo, hi)]
        if not inside:
            raise ops.OpError("There are no zooms in the kept part to reduce")
        short = sorted(inside, key=lambda z: float(z.get("end", 0)) - float(z.get("start", 0)))
        gone = short[: max(1, len(short) // 2)]
        for z in gone:
            out.append({"op": "remove_zoom", "args": {"start": float(z.get("start", 0))}})
        if len(gone) < len(inside):        # something is left to soften; with one zoom, removing it is the whole edit
            out.append({"op": "scale_zooms", "args": {"factor": 0.6}})
        music = ops._music_index(project)
        if music is not None and not project["tracks"][music].get("muted"):
            out.append({"op": "mute_music", "args": {}})
    elif name == "rule of thirds":
        for z in zooms:
            if abs(float(z.get("fx", 0.5)) - 0.5) > 0.01:
                continue                      # already off-centre, leave it where it is
            a, b = float(z.get("start", 0)), float(z.get("end", 0))
            if a < lo - 0.01 or b > hi + 0.01:
                continue                      # outside the kept part: it never shows, and add_zoom would refuse it
            side = 0.34 if a % 2 < 1 else 0.66
            out.append({"op": "remove_zoom", "args": {"start": a}})
            out.append({"op": "add_zoom", "args": {"start": a, "end": b,
                                                   "amount": float(z.get("amount", float(z.get("scale", 1.4)) - 1.0)),
                                                   "fx": side, "fy": 0.45}})
        if not out:
            raise ops.OpError("There are no centre zooms to move onto a third")
    elif name == "breathing room":
        if zooms:
            out.append({"op": "scale_zooms", "args": {"factor": 0.7}})
        music = ops._music_index(project)
        if music is not None and not project["tracks"][music].get("muted"):
            track = project["tracks"][music]
            out.append({"op": "set_music", "args": {"path": track.get("path"),
                                                    "volume": max(ops.MUSIC_MIN, float(track.get("volume", 0.18)) * 0.7)}})
        if not out:
            raise ops.OpError("Nothing to soften here: there are no zooms or music")
    elif name == "slow down":
        if not zooms:
            raise ops.OpError("There are no zooms to slow down")
        out.append({"op": "scale_zooms", "args": {"factor": 0.75}})
        for z in zooms:
            a, b = float(z.get("start", 0)), float(z.get("end", 0))
            others = [(float(o.get("start", 0)), float(o.get("end", 0))) for o in zooms if o is not z]
            # Grow into the silence on both sides, at most half of it, so two neighbours growing towards each
            # other still end up with a gap instead of an overlap.
            left = max([lo] + [e for _s, e in others if e <= a + 0.02])
            right = min([hi] + [s for s, _e in others if s >= b - 0.02])
            grow = min(1.0, max(0.0, (a - left) / 2), max(0.0, (right - b) / 2))
            if grow < 0.05:
                continue
            out.append({"op": "remove_zoom", "args": {"start": a}})
            out.append({"op": "add_zoom", "args": {"start": round(a - grow, 2), "end": round(b + grow, 2),
                                                   "amount": float(z.get("amount", 0.4)), "fx": float(z.get("fx", 0.5)),
                                                   "fy": float(z.get("fy", 0.5))}})
    elif name == "emphasis":
        points = [(float(o.get("start", 0)), float(o.get("end", 0))) for o in project.get("overlays") or [] if isinstance(o, dict)]
        points += [(float(t.get("start", 0)), float(t.get("end", 0))) for t in project.get("texts") or [] if isinstance(t, dict)]
        for a, b in sorted(points):
            a, b = max(lo, a), min(hi, b)
            start, end = round(a + 0.2, 2), round(b - 0.2, 2)
            if end - start < 0.5 or any(_covered(z, start, end) for z in zooms) or room(start, end)[1] - room(start, end)[0] < end - start:
                continue
            out.append({"op": "add_zoom", "args": {"start": start, "end": end, "amount": 0.6}})
            break
        if not out:
            raise ops.OpError("There is no picture or title to put emphasis on")
    return out
