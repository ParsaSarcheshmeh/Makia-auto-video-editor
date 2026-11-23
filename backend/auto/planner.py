"""Where do pictures and zooms go?  The model proposes, rules decide.

A 2B model is good at *noticing* "this sentence names a food" and at writing a
clear image prompt, and bad at counting seconds. So the work is split:

1. `sentence_units()`    group captions into sentences with start/end seconds.
2. `propose()`           the model reads the numbered sentences and returns
                         candidate moments: which sentence, which spoken word
                         triggers the picture, `explicit` (a concrete thing is
                         named: a food, an organ, a place) or `idea` (a concept
                         that can only be illustrated symbolically), an English
                         concept and an English image prompt.
3. `select()`            code turns candidates into a timeline using the
                         cadence the user asked for (a picture every
                         `image_min_gap`..`image_max_gap` seconds, plus extra
                         ones where something concrete is referenced).
4. `zoom_moments()`      punch-ins on the most emphasised moments, never under
                         a full-screen picture.
5. `validate()`          the same rules re-checked on the final list; the
                         result goes into the report and the Review tab.

Invariant for the cadence: after `select()`, no stretch of the video longer than
`image_max_gap` seconds is left without a picture unless the model gave nothing
usable to put there; `explicit` moments are never dropped for being close to each
other (only for being closer than `MIN_SEPARATION` seconds, which would flicker).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ai import subtitles as ai_subs

from . import brain, lang
from .options import Options

MIN_SEPARATION = 7.0        # seconds between two picture starts (a 4 s picture leaves ~3 s of presenter), whatever the cadence
EDGE_START = 1.8            # keep the presenter alone at the very start (the hook)
EDGE_END = 3.0              # ... and before the end
MAX_COVERAGE = 0.45         # pictures may hide the presenter for at most this share of the video
_PERSIAN = lang.FOREIGN                         # a letter of a non-Latin script: never in an English picture prompt

FLAVORS = {
    "illustration": "detailed realistic illustration, crisp sharp details, rich natural colours, the subject large in the frame",
    "photo": "natural photograph, soft daylight, shallow depth of field, sharp focus, high detail",
    "infographic": "clean flat illustration, bold simple shapes, warm clear colours, the subject large in the frame",
    "watercolor": "soft watercolour painting, gentle pastel palette, visible paper texture, calm mood",
}
# Appended to every prompt: the image models have no negative prompt in turbo mode, so what must not
# appear is said positively.
GUARD = "no text, no letters, no numbers, no watermark, no logo, no people, no faces"
# A picture of an action (eating, swallowing, drinking) needs hands or a figure: they are allowed, faces are not.
ACTION_GUARD = "no text, no letters, no numbers, no watermark, no logo, faceless stylised figure, no facial features, clear simple action"


# ─────────────────────────────────────────────────────────────
# 1. Sentences
# ─────────────────────────────────────────────────────────────
def sentence_units(captions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Captions grouped into sentences: `[{i, start, end, text, words: [(norm, start, end)]}]`."""
    units = []
    for n, idx in enumerate(ai_subs.build_units(captions)):
        caps = [captions[k] for k in idx]
        words = [(ai_subs._norm(w.get("text", "")), float(w.get("start", 0)), float(w.get("end", 0)))
                 for c in caps for w in (c.get("words") or [])]
        units.append({"i": n, "start": float(caps[0]["start"]), "end": float(caps[-1]["end"]),
                      "text": " ".join(str(c.get("text", "")) for c in caps).strip(), "words": words})
    return units


# ─────────────────────────────────────────────────────────────
# 2. The model's proposal
# ─────────────────────────────────────────────────────────────
_SCHEMA = {
    "type": "object",
    "properties": {
        "topic": {"type": "string"},
        "moments": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "sentence": {"type": "integer"}, "keyword": {"type": "string"},
                "strength": {"type": "string", "enum": ["explicit", "idea"]},
                "concept": {"type": "string"}, "prompt": {"type": "string"},
            },
            "required": ["sentence", "keyword", "strength", "concept", "prompt"],
        }},
    },
    "required": ["topic", "moments"],
}


def _system(options: Options, wanted: int) -> str:
    return (
        "You are the picture editor of an educational video lesson (the narration is Persian). Read the numbered sentences "
        "(each has its seconds) and choose the moments where a picture on screen helps the viewer understand. "
        "A concrete thing that is named or described (a food, a plant, an organ, a place, an object, an animal) is `explicit`. "
        "A general idea that can only be shown symbolically is `idea`. "
        f"For each moment give: the sentence number; `keyword`, copied exactly from that sentence (the Persian word that triggers the picture); "
        "a 4-8 word English `concept`; and an English image `prompt` of 25-45 words. The picture must show ONE REAL, concrete, instantly "
        "recognisable subject (an object, food, plant, animal, place, or a plain anatomical illustration) in sharp focus on a simple background. "
        "Never abstract art, glows, energy, auras, silhouettes, blobs or metaphors: if the idea is abstract, pick a concrete everyday object that stands for it. "
        "No people, no faces, no hands, no text, no letters. "
        f"Choose about {wanted} moments spread over the whole lesson, prefer `explicit` ones, and never two moments for the same idea."
    )


def propose(units: List[Dict[str, Any]], duration: float, options: Options, topic_hint: str = "") -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Ask the model for candidate moments. Returns (candidates, info); candidates may be empty."""
    mean_gap = (options.image_min_gap + options.image_max_gap) / 2
    wanted = max(3, int(round(duration / mean_gap * 1.6)) + 1)
    lines = "\n".join(f"{u['i']}. [{u['start']:.1f}-{u['end']:.1f}] {u['text']}" for u in units)
    user = (f"Topic: {topic_hint}\n" if topic_hint else "") + lines
    data, meta = brain.ask_json(_system(options, wanted), user, _SCHEMA, temperature=0.3, max_tokens=2200, language=options.language)
    info = {"model": meta.get("label", ""), "error": meta.get("error", ""), "topic": ""}
    if not isinstance(data, dict):
        return [], info
    info["topic"] = str(data.get("topic", ""))[:120]
    out = []
    for m in data.get("moments") or []:
        try:
            si = int(m["sentence"])
        except (KeyError, TypeError, ValueError):
            continue
        prompt = re.sub(r"\s+", " ", str(m.get("prompt", ""))).strip()
        if not 0 <= si < len(units) or len(prompt) < 20 or _PERSIAN.search(prompt):
            continue
        out.append({"sentence": si, "keyword": str(m.get("keyword", "")).strip(), "strength": m.get("strength", "idea"),
                    "concept": str(m.get("concept", "")).strip()[:80], "prompt": prompt[:400]})
    return out, info


# ─────────────────────────────────────────────────────────────
# 3. From candidates to a timeline
# ─────────────────────────────────────────────────────────────
def _keyword_time(unit: Dict[str, Any], keyword: str) -> float:
    """Second at which the trigger word is spoken (sentence start when it cannot be found)."""
    key = ai_subs._norm(keyword.split()[0]) if keyword.strip() else ""
    if key:
        for norm, start, _ in unit["words"]:
            if norm == key or (len(key) >= 3 and (norm.startswith(key) or key.startswith(norm) and len(norm) >= 3)):
                return start
    return unit["start"]


def _similar(a: str, b: str) -> bool:
    ta, tb = set(re.findall(r"[a-z]{4,}", a.lower())), set(re.findall(r"[a-z]{4,}", b.lower()))
    return bool(ta and tb) and len(ta & tb) / min(len(ta), len(tb)) >= 0.6


def _slot(unit: Dict[str, Any], cand: Dict[str, Any], options: Options, duration: float) -> Dict[str, Any]:
    start = max(EDGE_START, _keyword_time(unit, cand["keyword"]) - 0.25)
    # The picture arrives as the word is said, but never starts after the sentence ends.
    start = min(start, max(EDGE_START, unit["end"] - 1.0))
    # A picture stays while its sentence is being said (a short one flashes, a long one drags): the sentence's length, kept
    # within 0.6x .. 2x of the usual `image_seconds`.
    hold = max(0.6 * options.image_seconds, min(2.0 * options.image_seconds, unit["end"] + 0.4 - start))
    end = min(start + hold, duration - EDGE_END * 0.5)
    return {"start": round(start, 2), "end": round(end, 2), "sentence": unit["i"], "sentence_text": unit["text"],
            "keyword": cand["keyword"], "strength": cand["strength"], "concept": cand["concept"], "prompt": cand["prompt"]}


def select(cands: List[Dict[str, Any]], units: List[Dict[str, Any]], duration: float, options: Options) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Choose the final pictures. Returns (slots sorted by time, notes explaining skipped candidates)."""
    notes: List[str] = []
    slots = [_slot(units[c["sentence"]], c, options, duration) for c in cands]
    for s, c in zip(slots, cands):
        s["_rank"] = 0 if c["strength"] == "explicit" else 1
    usable = [s for s in slots if s["start"] < duration - EDGE_END and s["end"] - s["start"] >= 1.5]
    chosen: List[Dict[str, Any]] = []

    def conflicts(s: Dict[str, Any], min_sep: float) -> Optional[Dict[str, Any]]:
        for o in chosen:
            if abs(o["start"] - s["start"]) < min_sep or _similar(o["concept"], s["concept"]):
                return o
        return None

    # Pass 1: every explicit reference gets a picture (only flicker-level crowding is refused).
    for s in sorted((x for x in usable if x["_rank"] == 0), key=lambda x: x["start"]):
        clash = conflicts(s, MIN_SEPARATION)
        if clash:
            notes.append(f"skipped '{s['concept']}' at {s['start']:.0f}s: too close to '{clash['concept']}'")
            continue
        chosen.append(s)

    # Pass 2: close every stretch longer than `image_max_gap` with the best idea moment inside it.
    def gaps() -> List[Tuple[float, float]]:
        marks = [0.0] + sorted(s["start"] for s in chosen) + [duration]
        return [(a, b) for a, b in zip(marks, marks[1:]) if b - a > options.image_max_gap]

    ideas = [x for x in usable if x["_rank"] == 1]
    for _ in range(40):
        open_gaps = gaps()
        if not open_gaps:
            break
        a, b = max(open_gaps, key=lambda g: g[1] - g[0])
        mid = (a + b) / 2
        fits = [x for x in ideas if a + options.image_min_gap * 0.6 <= x["start"] <= b - options.image_min_gap * 0.6 and not conflicts(x, options.image_min_gap * 0.6)]
        if not fits:
            notes.append(f"no picture idea fits between {a:.0f}s and {b:.0f}s")
            break
        pick = min(fits, key=lambda x: abs(x["start"] - mid))
        chosen.append(pick)
        ideas.remove(pick)

    chosen.sort(key=lambda s: s["start"])
    # A picture ends before the next one begins (with a short breath) and never outlasts its welcome.
    for k, s in enumerate(chosen):
        nxt = chosen[k + 1]["start"] - 0.4 if k + 1 < len(chosen) else duration
        s["end"] = round(max(s["start"] + 1.5, min(s["end"], nxt)), 2)
    # Coverage cap: drop the weakest (idea) pictures first.
    while chosen and sum(s["end"] - s["start"] for s in chosen) > MAX_COVERAGE * duration:
        weakest = max(chosen, key=lambda s: (s["_rank"], -(s["end"] - s["start"])))
        chosen.remove(weakest)
        notes.append(f"dropped '{weakest['concept']}' to keep the presenter on screen")
    for k, s in enumerate(chosen, start=1):
        s["id"] = f"img_{k:02d}"
        s.pop("_rank", None)
    return chosen, notes


_ONE_SCHEMA = {"type": "object", "properties": {"keyword": {"type": "string"}, "concept": {"type": "string"}, "prompt": {"type": "string"}},
               "required": ["keyword", "concept", "prompt"]}


def open_gaps(slots: List[Dict[str, Any]], duration: float, options: Options) -> List[Tuple[float, float]]:
    """Stretches of the video longer than `image_max_gap` seconds with no picture, longest first."""
    marks = [0.0] + sorted(s["start"] for s in slots) + [duration]
    return sorted(((a, b) for a, b in zip(marks, marks[1:]) if b - a > options.image_max_gap), key=lambda g: g[0] - g[1])


def gap_candidates(slots: List[Dict[str, Any]], units: List[Dict[str, Any]], duration: float, options: Options) -> List[Dict[str, Any]]:
    """One more candidate for each stretch that is still too long without a picture.

    The first proposal can be thin (a lesson may name only a few concrete things). For every open
    gap the model is asked about the one sentence nearest the middle of it: "what real object stands
    for this?". The answer goes through the same rules as every other candidate in `select()`.
    """
    out: List[Dict[str, Any]] = []
    for a, b in open_gaps(slots, duration, options):
        lo, hi = a + options.image_min_gap * 0.6, b - options.image_min_gap * 0.6
        pool = [u for u in units if lo <= u["start"] <= hi]
        if not pool:
            continue
        unit = min(pool, key=lambda u: abs((u["start"] + u["end"]) / 2 - (a + b) / 2))
        data, _ = brain.ask_json(
            "You are the picture editor of an educational video lesson (Persian narration). For the sentence given, choose ONE real, concrete, "
            "instantly recognisable object or scene that helps the viewer (an object, food, plant, animal, place or plain anatomical illustration), in "
            "sharp focus on a simple background; if the sentence is abstract, pick a concrete everyday object that stands for it. Never abstract art, glows, "
            "silhouettes or metaphors; no people, faces, hands, text or letters. Reply with `keyword` (the Persian word of the sentence that triggers it), "
            "a 4-8 word English `concept` and an English image `prompt` of 25-45 words.",
            f"Sentence: {unit['text']}", _ONE_SCHEMA, temperature=0.4, max_tokens=300, language=options.language)
        if not isinstance(data, dict):
            continue
        prompt = re.sub(r"\s+", " ", str(data.get("prompt", ""))).strip()
        if len(prompt) < 20 or _PERSIAN.search(prompt):
            continue
        out.append({"sentence": unit["i"], "keyword": str(data.get("keyword", "")).strip(), "strength": "idea",
                    "concept": str(data.get("concept", "")).strip()[:80], "prompt": prompt[:400]})
    return out


def build_style(options: Options, slot: Optional[Dict[str, Any]] = None) -> str:
    return f"{FLAVORS.get(options.image_flavor, FLAVORS['illustration'])}, {guard_for(slot or {})}"


def guard_for(slot: Dict[str, Any]) -> str:
    return ACTION_GUARD if slot.get("kind") == "action" else GUARD


def final_prompt(slot: Dict[str, Any], options: Options) -> str:
    """The text sent to the image model: the model's subject + the one style used for every picture."""
    base = slot["prompt"].rstrip(" .,")
    return f"{base}. {build_style(options, slot)}"


# ─────────────────────────────────────────────────────────────
# 4. Zooms
# ─────────────────────────────────────────────────────────────
def zoom_moments(captions: List[Dict[str, Any]], slots: List[Dict[str, Any]], duration: float, options: Options) -> List[Dict[str, float]]:
    """Gentle punch-ins on emphasised words: about one per 12 s, at least 7 s apart, never under a picture."""
    if not options.zooms:
        return []
    covered = [(s["start"] - 0.3, s["end"] + 0.3) for s in slots]
    marks = [(float(w["start"]), float(w["end"])) for c in captions for w in c.get("words", []) if w.get("is_important")]
    out: List[Dict[str, float]] = []
    budget = max(1, int(duration / 12))
    last = -99.0
    for start, end in sorted(marks):
        if len(out) >= budget:
            break
        a, b = max(0.0, start - 0.35), min(duration - 0.5, start + 2.4)
        if a - last < 7.0 or b - a < 1.2 or any(a < hi and b > lo for lo, hi in covered):
            continue
        out.append({"start": round(a, 2), "end": round(b, 2), "amount": 0.32})
        last = b
    return out


# ─────────────────────────────────────────────────────────────
# 5. Re-check
# ─────────────────────────────────────────────────────────────
def validate(slots: List[Dict[str, Any]], duration: float, options: Options) -> List[Dict[str, str]]:
    """Rule check of a finished plan: `[{level, text}]`, empty when everything holds."""
    issues: List[Dict[str, str]] = []
    marks = sorted(slots, key=lambda s: s["start"])
    for s in marks:
        if s["start"] < 0 or s["end"] > duration + 0.05 or s["end"] - s["start"] < 1.0:
            issues.append({"level": "error", "text": f"{s['id']} has an impossible time range"})
    for a, b in zip(marks, marks[1:]):
        if b["start"] < a["end"] - 0.01:
            issues.append({"level": "error", "text": f"{a['id']} and {b['id']} overlap"})
        if b["start"] - a["start"] < MIN_SEPARATION - 0.01:
            issues.append({"level": "warn", "text": f"{a['id']} and {b['id']} are only {b['start'] - a['start']:.1f}s apart"})
    edges = [0.0] + [s["start"] for s in marks] + [duration]
    for a, b in zip(edges, edges[1:]):
        if b - a > options.image_max_gap + 1.0:
            issues.append({"level": "warn", "text": f"no picture between {a:.0f}s and {b:.0f}s ({b - a:.0f}s)"})
    shown = sum(s["end"] - s["start"] for s in marks)
    if duration and shown / duration > MAX_COVERAGE + 0.02:
        issues.append({"level": "warn", "text": f"pictures cover {shown / duration:.0%} of the video"})
    return issues
