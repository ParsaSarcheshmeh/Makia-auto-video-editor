"""Whole-video looks: what "make it look great" means as concrete edits.

A person says "edit this video with great visuals" and expects a finished pass, not one zoom. A look is that pass,
written once, in code, so the same request always produces the same kind of edit and every part of it is still a normal
op that the project check and the claim check see:

    the dead air at both ends is cut      (a video rarely starts on the word and ends on it)
    one zoom per sentence, framed well    (thirds for the looks that move, centre for the calm one)
    the music sits under the voice        (only when the project already has music)

`plan()` is read-only and returns the ops plus what they mean, so the agent can show the user the plan first;
`apply()` runs it through `ops.apply_principle`, which keeps everything atomic.

Times are source seconds inside the kept part, like every other op.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from . import ops, phrasebook

# A look is a small set of numbers, not a style name: `zoom` is the zoom amount (scale - 1), `thirds` moves the frame
# off centre, `head`/`tail` are the seconds kept around the first and last word, `music` is the mix level (None keeps
# whatever the project has), and `hook` is extra zoom on the opening sentence (0 for none).
LOOKS: Dict[str, Dict[str, Any]] = {
    "clean": {
        "label": "Clean",
        "hint": "Cuts the dead air at both ends, one steady zoom per sentence, a light grade, music untouched: nothing showy.",
        "zoom": 0.30, "thirds": False, "head": 0.15, "tail": 0.35, "music": None, "hook": 0.0,
        "grade": "punch", "grade_strength": 0.35,
    },
    "punchy": {
        "label": "Punchy",
        "hint": "Cuts the dead air, a stronger zoom on every sentence with a punch on the opening, a bold grade, music a little under the voice.",
        "zoom": 0.45, "thirds": True, "head": 0.10, "tail": 0.20, "music": 0.16, "hook": 0.15,
        "grade": "punch", "grade_strength": 0.75,
    },
    "cinematic": {
        "label": "Cinematic",
        "hint": "Long, gentle zooms off centre, more air at both ends, a teal-and-orange grade, softer music: calm and filmic.",
        "zoom": 0.22, "thirds": True, "head": 0.30, "tail": 0.70, "music": 0.28, "hook": 0.0,
        "grade": "cinematic", "grade_strength": 0.7,
    },
    "intro": {
        "label": "Intro",
        "hint": "A marketing opening: the dead air cut, a punch on the first line, a 3D tilt on the first clip, an animated hook title, a warm colour switch after the hook, music under the voice.",
        "zoom": 0.42, "thirds": True, "head": 0.08, "tail": 0.24, "music": 0.18, "hook": 0.22,
        "grade": "punch", "grade_strength": 0.6,
    },
}

# The words people use for a finished, handsome video. "a very good edited video" and "make it look great" both mean
# the strong pass, not the quietest one; "clean", "simple" and "professional" are the ones that ask for restraint.
ALIASES = {"great visuals": "cinematic", "beautiful": "cinematic", "film": "cinematic", "filmic": "cinematic",
           "cinema": "cinematic", "great": "cinematic", "amazing": "cinematic", "stunning": "cinematic",
           "excellent": "cinematic", "perfect": "cinematic", "best": "cinematic", "very good": "cinematic",
           "good": "cinematic", "energetic": "punchy", "exciting": "punchy", "viral": "punchy", "pop": "punchy",
           "dynamic": "punchy", "fast": "punchy", "minimal": "clean", "simple": "clean", "professional": "clean",
           "intro": "intro", "marketing": "intro", "promo": "intro", "promotional": "intro", "teaser": "intro",
           "trailer": "intro", "advert": "intro", "advertisement": "intro", "brand video": "intro",
           "قشنگ": "cinematic", "سینمایی": "cinematic", "عالی": "cinematic", "زیبا": "cinematic", "خوب": "cinematic",
           "پرانرژی": "punchy", "هیجانی": "punchy", "ساده": "clean", "تمیز": "clean", "حرفه‌ای": "clean",
           "تبلیغ": "intro", "تبلیغاتی": "intro", "اینترو": "intro", "معرفی": "intro", "تریلر": "intro"}

# How a whole-video request is worded: a verb that covers the whole video, and no concrete second or item in it.
_WHOLE_EN = re.compile(r"\b(edit|editing|re-?edit|finish|polish|improve|upgrade|beautify|keep (it|this)|make (it|this|the video)|"
                       r"fix (it|this|the video)|make it better|better video|intro|marketing|promo|teaser|advert|trailer|"
                       r"great visuals|look(s)? (good|great|nice|beautiful|professional|cinematic)|"
                       r"(very )?good (edit|edited|editing)|best (edit|editing))\b", re.I)
_WHOLE_FA = re.compile(r"(ادیت|ویرایش|ببر|بساز|درستش کن|بهترش کن|قشنگ|حرفه‌ای|خوبش کن|جلوه|زیباش|تبلیغ|اینترو|معرفی|تریلر)")
# Anything this concrete is a normal request, not a whole-video one: a time, a sentence, a named part.
_CONCRETE = re.compile(r"(\d+\s*(s|sec|ثانیه|دقیقه)|from \d|to \d|zoom|زوم|music|موسیقی|title|تیتر|subtitle|زیرنویس|"
                       r"caption|کپشن|volume|صدا|cut|ببر از|trim)", re.I)


def name_of(word: str) -> Optional[str]:
    """The look a word names ("قشنگ" -> cinematic), or None."""
    text = " ".join(str(word or "").lower().split())
    if text in LOOKS:
        return text
    return ALIASES.get(text)


def of(message: str) -> Optional[str]:
    """The look a whole-video message asks for, or None when the message names something concrete.

    "edit this video with great visuals" -> "cinematic"; "add a zoom at 4 seconds" -> None, because it already says
    what it wants. The default for a plain whole-video request ("make it good") is "clean".
    """
    text = " ".join(str(message or "").split())
    if not text:
        return None
    low = text.lower()
    # "give this video the cinematic look" names the look and the video: nothing concrete to do instead.
    if re.search(r"video|clip|ویدیو|کلیپ", low) and not _CONCRETE.search(text):
        for phrase in sorted(list(LOOKS) + list(ALIASES), key=len, reverse=True):
            if re.search(rf"\b{re.escape(phrase)}\b", low):
                return phrase if phrase in LOOKS else ALIASES[phrase]
    if _CONCRETE.search(text):
        return None
    if not (_WHOLE_EN.search(text) or _WHOLE_FA.search(text)):
        return None
    for phrase in sorted(ALIASES, key=len, reverse=True):     # "great visuals" before "great"
        if phrase in low:
            return ALIASES[phrase]
    for word in re.findall(r"[a-zآ-ی]+", low):
        found = name_of(word)
        if found:
            return found
    return "clean"


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def plan(project: Dict[str, Any], duration: float = 0.0, look: str = "clean",
         intensity: float = 1.0) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The ops a look means for this project, and a note saying what they do.

    Reads the captions to find the first and last word and one stretch per sentence, so nothing here is invented: an
    empty transcript means no trim and no rhythm, and the note says so. Stretches that already carry a zoom are left
    alone, so asking twice does not stack zooms on top of each other.
    """
    name = name_of(look) or (look if look in LOOKS else None)
    if not name:
        raise ops.OpError(f"I do not know the look '{look}'. The looks are: {', '.join(LOOKS)}")
    spec = LOOKS[name]
    power = _clamp(float(intensity or 1.0), 0.5, 1.5)
    d, lo, hi = ops.window(project, duration)
    blocks = phrasebook.speech_blocks(project, lo, hi)
    out: List[Dict[str, Any]] = []
    note: Dict[str, Any] = {"look": name, "label": spec["label"], "intensity": round(power, 2),
                           "sentences": len(blocks), "zooms": 0, "music": None, "trimmed": None,
                           "said": ""}

    # 1. The dead air at both ends. Kept to a breath, not a hard cut on the syllable, and only when there is real
    #    silence to lose: a video already starting on the word loses nothing.
    start, end = lo, hi
    if blocks:
        if blocks[0][0] - lo > 0.30:
            start = round(max(0.0, blocks[0][0] - float(spec["head"])), 2)
        if hi - blocks[-1][1] > 0.40:
            # Never beyond the file: the last word can sit a tenth of a second before the end, and the look's own tail
            # must not push the kept part past the video.
            end = round(min(hi, blocks[-1][1] + float(spec["tail"])), 2)
    if end - start >= 1.0 and (abs(start - lo) > 0.01 or abs(end - hi) > 0.01):
        out.append({"op": "set_trim", "args": {"start": max(0.0, start), "end": end}})
        note["trimmed"] = [round(max(0.0, start), 2), round(end, 2)]
        lo, hi = max(0.0, start), end

    # 2. One zoom per sentence, fitted between its neighbours. The opening sentence gets the hook's extra punch.
    taken: List[Tuple[float, float]] = [(float(z.get("start", 0)), float(z.get("end", 0)))
                                        for z in (project.get("edit") or {}).get("zooms") or [] if isinstance(z, dict)]
    shaped: List[Tuple[float, float]] = []          # spans already restyled once, so two sentences cannot fight
    for n, (a, b) in enumerate(blocks):
        a, b = max(lo, a), min(hi, b)
        if b - a < 0.8:
            continue                                    # too short to hold a zoom without flashing
        amount = float(spec["zoom"]) * power + (float(spec["hook"]) * power if n == 0 else 0.0)
        amount = round(_clamp(amount, ops.ZOOM_MIN, 0.9), 2)
        fx = 0.5 if not spec["thirds"] else (0.34 if n % 2 == 0 else 0.66)
        # The zoom that covers most of this sentence, and only when it really is this sentence's zoom: a neighbour
        # that merely overlaps the first tenth of a second must not be restyled for it.
        best, best_overlap = None, 0.0
        for zs, ze in taken:
            overlap = min(ze, b) - max(zs, a)
            if overlap > best_overlap:
                best, best_overlap = (zs, ze), overlap
        covered = best if best and best_overlap >= 0.6 * (b - a) and best not in shaped else None
        if covered:
            # A sentence that already has a zoom keeps its place but takes the look's framing and strength, so asking
            # for a look on an already-edited project still changes it instead of saying there is nothing to do.
            old = next((z for z in (project.get("edit") or {}).get("zooms") or []
                        if isinstance(z, dict) and abs(float(z.get("start", 0)) - covered[0]) < 0.02
                        and abs(float(z.get("end", 0)) - covered[1]) < 0.02), None)
            if old is not None:
                same_amount = abs(float(old.get("amount", 0)) - amount) < 0.02
                same_side = abs(float(old.get("fx", 0.5)) - fx) < 0.01
                if not (same_amount and same_side):
                    out.append({"op": "remove_zoom", "args": {"start": covered[0]}})
                    out.append({"op": "add_zoom", "args": {"start": covered[0], "end": covered[1], "amount": amount,
                                                           "fx": fx, "fy": 0.45}})
                    note["restyled"] = note.get("restyled", 0) + 1
                    shaped.append(covered)
            continue
        left, right = lo, hi
        for zs, ze in taken:
            if ze <= a + 0.02:
                left = max(left, ze)
            elif zs >= b - 0.02:
                right = min(right, zs)
            else:
                left, right = a, b
        span = min(max(2.2, min(6.0, b - a)), max(0.0, right - left))
        if span < ops.ZOOM_SHORTEST:
            continue
        mid = min(max((a + b) / 2, left + span / 2), right - span / 2)
        zs, ze = round(mid - span / 2, 2), round(mid + span / 2, 2)
        out.append({"op": "add_zoom", "args": {"start": zs, "end": ze, "amount": amount, "fx": fx, "fy": 0.45}})
        taken.append((zs, ze))
        note["zooms"] += 1

    # 3. Grade: one colour pass over every clip, so the whole video reads as one piece. A project that already
    #    carries this exact grade is left alone; a different one is replaced, because the look is the whole point.
    grade, grade_strength = spec.get("grade"), spec.get("grade_strength")
    if grade:
        e = project.get("edit") or {}
        have, have_strength = str(e.get("look") or "none"), float(e.get("lookStrength", 1.0) or 1.0)
        if have != grade or abs(have_strength - float(grade_strength)) > 0.02:
            out.append({"op": "set_look", "args": {"look": grade, "strength": float(grade_strength)}})
            note["grade"] = grade
            note["grade_strength"] = float(grade_strength)

    # 3b. The intro's beats, taken from how marketing openings are cut: a pattern interrupt in the first seconds
    #     (one hero 3D tilt and a kinetic hook title), then a colour accent under the value line. The full formula is
    #     hook, promise, brand; an edit can make the first two without inventing a brand or a script.
    if name == "intro":
        from compose import clip_length
        from .preview import clips_of

        first = next((c for c in clips_of(project) if c.get("kind", "video") == "video"), None)
        if first is not None:
            raw_span = min(2.6, float(clip_length(first)))
            span = min(round(raw_span, 2), raw_span)       # never round past the clip's end
            if span >= 1.0:
                out.append({"op": "set_clip_motion", "args": {"clip_id": first["id"], "property": "tiltX",
                           "points": [{"seconds": 0, "v": round(-8 * power, 1), "ease": "out"},
                                      {"seconds": span, "v": 0, "ease": "inout"}]}})
                out.append({"op": "set_clip_motion", "args": {"clip_id": first["id"], "property": "scale",
                           "points": [{"seconds": 0, "v": round(1 + 0.06 * power, 3), "ease": "out"},
                                      {"seconds": span, "v": 1, "ease": "inout"}]}})
                note["tilt"] = [first.get("id"), span]
        if blocks:
            hook_a, hook_b = max(lo, blocks[0][0]), min(hi, blocks[0][1])
            captions = sorted((c for c in project.get("captions") or [] if isinstance(c, dict)),
                              key=lambda c: float(c.get("start", 0) or 0))
            title = ""
            opening = next((c for c in captions
                            if float(c.get("end", 0) or 0) > hook_a and float(c.get("start", 0) or 0) < hook_b), None)
            if opening:
                words = [str(w.get("text") or "").strip() for w in opening.get("words") or []
                         if str(w.get("text") or "").strip()]
                picked: List[str] = []
                for word in words[:6]:
                    if picked and len(" ".join([*picked, word])) > 28:
                        break
                    picked.append(word[:28])
                title = " ".join(picked) if picked else str(opening.get("text") or "").strip()[:28]
                title = title.strip(" .,،؛;:!?…")
            busy = any(float(t.get("start", 0) or 0) < hook_b and float(t.get("end", 0) or 0) > hook_a
                       for t in project.get("texts") or [] if isinstance(t, dict))
            title_a = min(hi, max(lo, round(hook_a + 0.05, 2)))
            title_b = min(hi, max(title_a, round(hook_a + 2.6, 2)))
            if title and len(title) >= 2 and not busy and hook_b - hook_a >= 0.8 and title_b - title_a >= 0.8:
                out.append({"op": "add_text", "args": {"text": title, "start": title_a, "end": title_b,
                                                       "x": 50, "y": 43, "size": 11, "anim": "pop"}})
                note["hook_title"] = title
            accent_a = min(hi, max(lo, round(min(hi, hook_b + 0.1), 2)))
            accent_b = min(hi, max(accent_a, round(min(hi, hook_b + 2.1), 2)))
            if accent_b - accent_a >= 1.0:
                out.append({"op": "add_grade_range", "args": {"look": "warm", "start": accent_a,
                                                              "end": accent_b, "strength": 0.4}})
                note["colour_switch"] = [accent_a, accent_b]

    # 4. Music: only a track that is already there can be turned down. A look never downloads or guesses a song.
    index = ops._music_index(project)
    if index is not None and spec["music"] is not None:
        track = (project.get("tracks") or [])[index]
        if not track.get("muted") and abs(float(track.get("volume", 0.0)) - float(spec["music"])) > 0.01:
            out.append({"op": "set_music", "args": {"path": track.get("path"), "volume": float(spec["music"])}})
            note["music"] = float(spec["music"])

    if not blocks:
        note["said"] = ("There are no captions, so I cannot see where the sentences begin: the cut, the zooms and the "
                        "hook title were left as they are"
                        + (", the 3D tilt was added" if note.get("tilt") else "")
                        + (f", and the {note['grade']} grade was applied. " if note.get("grade") else ". ")
                        + "Transcribe the video and ask again for the full pass.")
    elif not out:
        note["said"] = ("Nothing to do: the video already starts and ends on the words and every sentence has its zoom.")
    else:
        bits = []
        if note["trimmed"]:
            bits.append(f"kept {note['trimmed'][0]:.1f}-{note['trimmed'][1]:.1f} s")
        if note["zooms"]:
            bits.append(f"{note['zooms']} zoom{'s' if note['zooms'] != 1 else ''}")
        if note.get("restyled"):
            bits.append(f"{note['restyled']} zoom{'s' if note['restyled'] != 1 else ''} reframed")
        if note.get("grade"):
            bits.append(f"{note['grade']} grade at {int(note['grade_strength'] * 100)}%")
        if note.get("tilt"):
            bits.append(f"a 3D tilt on {note['tilt'][0]} for {note['tilt'][1]:g} s")
        if note.get("hook_title"):
            bits.append(f"a pop-in hook title «{note['hook_title']}»")
        if note.get("colour_switch"):
            bits.append(f"a warm switch at {note['colour_switch'][0]:.2f}-{note['colour_switch'][1]:.2f} s")
        if note["music"] is not None:
            bits.append(f"music at {int(note['music'] * 100)}%")
        note["said"] = f"{spec['label']} look: " + ", ".join(bits) + "."
    return out, note


def apply(project: Dict[str, Any], *, duration: float = 0.0, look: str = "clean",
          intensity: float = 1.0) -> Tuple[Dict[str, Any], str, List[str]]:
    """Run a look on the project: the same shape as every op, so the caller keeps it only when the check passes."""
    planned, note = plan(project, duration, look, intensity)
    if not planned:
        raise ops.OpError(note["said"] or "Nothing to change")
    new_project, _summary, changed = ops.apply_principle(project, planned, duration=duration)
    return new_project, note["said"], changed
