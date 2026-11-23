"""Chapters: the named parts of a lesson, with the second of the *finished* video each one starts.

Long educational videos are easier to follow, and to find things in, when they are split into named parts (a chapter list
under a video, or section titles). `make()` asks the model to read the numbered lines and mark where a new part begins, with
a short title in the narration's language. Code gates the answer (ascending lines, the first chapter at the start, parts of at
least `MIN_PART` seconds, at most `MAX_CHAPTERS`), turns lines into seconds of the finished video through `to_output` (after
the trim and the cuts), and `as_text()` writes the usual "0:00 Title" list.

Videos shorter than `MIN_VIDEO` seconds get none: a minute of speech is one idea.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List

from . import brain

MIN_VIDEO = 75.0            # seconds of finished video below which no chapters are made
MIN_PART = 20.0             # a chapter lasts at least this long
MAX_CHAPTERS = 8

_SCHEMA = {
    "type": "object",
    "properties": {"chapters": {"type": "array", "items": {
        "type": "object", "properties": {"line": {"type": "integer"}, "title": {"type": "string"}}, "required": ["line", "title"]}}},
    "required": ["chapters"],
}


def make(lines: List[Dict[str, Any]], to_output: Callable[[float], float], total: float, language: str = "fa", topic: str = "") -> Dict[str, Any]:
    """`lines` are `{start, text}` of every subtitle (seconds of the source file). Returns `{items: [{t, title, line}], text, error}`."""
    out: Dict[str, Any] = {"items": [], "text": "", "error": ""}
    if total < MIN_VIDEO or len(lines) < 4:
        return out
    listing = "\n".join(f"L{k} [{to_output(float(l['start'])):.0f}s] {l['text']}" for k, l in enumerate(lines))
    system = (
        "You split an educational talking-head video into chapters, the way a good editor labels a long lesson. Read the numbered "
        "narration lines (each has its second in the finished video). Mark the line where a NEW part of the lesson begins: a new topic, "
        "a new question, a new step. The first chapter starts at line 0. Give each a short title (2 to 5 words) in the language of the narration, "
        "naming the content (not 'Introduction part 2'). Between 3 and 8 chapters for a long video; fewer for a short one; each part lasts at "
        "least twenty seconds. Answer with line numbers."
    )
    data, meta = brain.ask_json(system, (f"Topic: {topic}\n" if topic else "") + f"Video length {total:.0f}s.\n\n{listing}", _SCHEMA,
                                temperature=0.3, max_tokens=500, language=language, think=450)
    out["error"] = meta.get("error", "")
    if not isinstance(data, dict):
        return out
    seen: List[Dict[str, Any]] = []
    for c in data.get("chapters") or []:
        try:
            k = int(c["line"])
        except (KeyError, TypeError, ValueError):
            continue
        title = re.sub(r"\s+", " ", str(c.get("title", ""))).strip(" .:-")[:60]
        if not 0 <= k < len(lines) or len(title) < 2:
            continue
        t = 0.0 if not seen else to_output(float(lines[k]["start"]))
        if seen and (k <= seen[-1]["line"] or t - seen[-1]["t"] < MIN_PART or total - t < MIN_PART * 0.6):
            continue
        seen.append({"t": round(max(0.0, t), 1), "title": title, "line": k})
    if seen and seen[0]["line"] != 0:
        seen[0] = {**seen[0], "t": 0.0}                       # a list of chapters always opens at 0:00
    if len(seen) >= 2:
        out["items"] = seen[:MAX_CHAPTERS]
        out["text"] = as_text(out["items"])
    return out


def as_text(items: List[Dict[str, Any]]) -> str:
    """The "0:00 Title" list used under videos (hours only when needed)."""
    def stamp(t: float) -> str:
        s = int(t)
        return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"
    return "\n".join(f"{stamp(i['t'])} {i['title']}" for i in items)
