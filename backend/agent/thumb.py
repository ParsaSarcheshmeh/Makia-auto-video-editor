"""Covers for a video: a 1600x1000 picture made of words, not a frame grabbed from the video.

A cover is a soft two-tone background in the brand palette, a headline in the display serif, a short kicker above
it and the brand mark below — the same 1600x1000 shape and fonts the website's covers use.

How it is drawn: `render()` writes an ASS file and lets ffmpeg's libass paint it over a solid `color` source frame.
That reuses the subtitle engine the export already depends on, so Arabic/Persian letters stay joined and
right-to-left without adding a single Python package: no HarfBuzz, no Pillow, only ffmpeg and the fonts the
project already ships.

    thumb.render({"headline": "...", "kicker": "...", "accent": "anar"}, out_png)

`plan()` asks the routable `thumbtext` task for a few candidate headlines and drops any that break the size limits,
so a caller can offer choices without showing a headline that would not fit.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

W, H = 1600, 1000
HEADLINE_MAX = 34      # characters; a longer headline is dropped rather than shrunk into unreadability
KICKER_MAX = 60

# The brand lines under the headline. Kept here so a render call only has to name the words, and overridable per
# cover (`plan["brand"]`, `plan["tagline"]`) for another channel on the same studio.
BRAND = {"name": "مهرکارکال", "tagline": "طب سنتی · طب سوزنی · روش زندگی"}

# Brand colours as RGB. "anar" is the pomegranate red of the site, "ink" the doctor's dark blue.
TONES: Dict[str, Dict[str, tuple]] = {
    "anar": {"bg": (250, 241, 236), "wash": (246, 224, 216), "accent": (181, 30, 35), "ink": (24, 39, 60),
             "sub": (150, 120, 105)},
    "ink": {"bg": (243, 246, 249), "wash": (222, 232, 242), "accent": (24, 39, 60), "ink": (24, 39, 60),
            "sub": (110, 122, 138)},
}


class CoverError(RuntimeError):
    """The cover could not be drawn; the message is written for the user to read."""


def _tone(plan: Dict[str, Any]) -> Dict[str, tuple]:
    """The palette a cover wears; an unknown accent falls back to the warm one instead of failing."""
    return TONES.get(str(plan.get("accent", "anar")), TONES["anar"])


def _ass_colour(rgb: tuple, alpha: int = 0) -> str:
    """ASS wants &HAABBGGRR (alpha first, then blue-green-red), the reverse of RGB."""
    r, g, b = rgb
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def _clean(text: Any) -> str:
    """One line of safe ASS text.

    Braces open an override block and a newline ends the Dialogue line, so both are removed; runs of whitespace
    collapse to one space so a wrapped headline does not gain double spaces.
    """
    return " ".join(str(text or "").replace("{", "").replace("}", "").replace("\\", "").split())


def _wrap(text: Any, per_line: int = 16) -> str:
    """Break a long headline at a word boundary into at most two lines, joined by ASS's line break (\\\\N).

    Example: "چرا لپ‌تاپ وسط رندر هنگ می‌کند" becomes two centred lines instead of one that runs off the
    frame. A headline that needs a third line keeps the first two: the size limits in `plan()` are what normally
    stop that from happening.
    """
    text = _clean(text)
    if len(text) <= per_line:
        return text
    lines: List[str] = []
    cur = ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if len(trial) <= per_line or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return "\\N".join(lines[:2])


def build_ass(plan: Dict[str, Any]) -> str:
    """The ASS script for one cover: four styles pinned to the frame's corners, one Dialogue line each.

    `PlayResX/Y` is the cover's pixel size, so a font size in the styles is a pixel size and the result is the same
    at any resolution ffmpeg runs at.
    """
    tone = _tone(plan)
    headline = _wrap(plan.get("headline", ""))
    kicker = _clean(plan.get("kicker", ""))
    brand = _clean(plan.get("brand") or BRAND["name"])
    tagline = _clean(plan.get("tagline") or BRAND["tagline"])
    return (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {W}\nPlayResY: {H}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Kicker,Vazirmatn,40,{_ass_colour(tone['accent'])},&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,9,120,120,150,1\n"
        f"Style: Title,Markazi Text,118,{_ass_colour(tone['ink'])},&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,7,120,120,430,1\n"
        f"Style: Brand,Markazi Text,58,{_ass_colour(tone['ink'])},&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,1,120,1000,120,1\n"
        f"Style: Sub,Vazirmatn,30,{_ass_colour(tone['sub'])},&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,1,120,1000,70,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        f"Dialogue: 0,0:00:00.00,0:00:10.00,Kicker,,0,0,0,,{kicker}\n"
        f"Dialogue: 0,0:00:00.00,0:00:10.00,Title,,0,0,0,,{headline}\n"
        f"Dialogue: 0,0:00:00.00,0:00:10.00,Brand,,0,0,0,,{brand}\n"
        f"Dialogue: 0,0:00:00.00,0:00:10.00,Sub,,0,0,0,,{tagline}\n"
    )


def render(plan: Dict[str, Any], out: Path, *, timeout: int = 120) -> Path:
    """Draw one 1600x1000 cover PNG at `out`. Raises `CoverError` with ffmpeg's own reason on failure.

    The background is painted by a `geq` expression that walks every row `Y` and mixes the two brand colours, so the
    wash has no edge anywhere in the frame; the words come from `build_ass()` on top of it.
    """
    from editor import FONTS_DIR, _filter_path  # the project's own helper: fonts folder + an ffmpeg-safe path

    tone = _tone(plan)
    bg, top = tone["bg"], tone["wash"]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    base = f"color=c=0x{bg[0]:02X}{bg[1]:02X}{bg[2]:02X}:s={W}x{H}"
    with tempfile.TemporaryDirectory() as tmp:
        ass = Path(tmp) / "cover.ass"
        ass.write_text(build_ass(plan), encoding="utf-8")
        vf = (
            "format=rgb24,"
            f"geq=r='{bg[0]}+({top[0]}-{bg[0]})*Y/H':g='{bg[1]}+({top[1]}-{bg[1]})*Y/H':b='{bg[2]}+({top[2]}-{bg[2]})*Y/H',"
            f"ass=filename={_filter_path(ass)}:fontsdir={_filter_path(FONTS_DIR)}"
        )
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", base, "-vf", vf, "-frames:v", "1", "-update", "1", str(out)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise CoverError(f"The cover could not be drawn: {exc}") from exc
    if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        raise CoverError("The cover could not be drawn: " + (proc.stderr[-400:] or "ffmpeg wrote no file"))
    return out


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "plans": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "headline": {"type": "string"},
                    "kicker": {"type": "string"},
                    "accent": {"type": "string", "enum": ["anar", "ink"]},
                },
                "required": ["headline", "kicker"],
            },
        }
    },
    "required": ["plans"],
}

_PLAN_SYSTEM = (
    "You write short Persian cover text for a tech video. "
    "headline: at most 26 Persian characters, the hook, no full stop, no quotes. "
    "kicker: at most 40 characters, a topic label like «تست سخت‌افزار · رندر». accent: 'anar' (warm) or 'ink' (cool). "
    "No emojis, no numbering, no explanation.\n"
    'Answer with ONLY this JSON and nothing else: {"plans": [{"headline": "...", "kicker": "...", "accent": "anar"}]}'
)

# The answer is asked for as plain JSON text rather than through the API's JSON mode: the local agent server answers an
# empty message when a response format is forced on it, while it writes this shape cleanly when asked in words. The
# token budget covers the model's thinking as well as the answer, and a short think budget leaves room for the words;
# with the whole budget spent thinking, the JSON arrived cut in half and could not be parsed.
PLAN_ASK = {"think": 200, "temperature": 0.8, "max_tokens": 2400}


def plan(brief: str, *, count: int = 3, complete: Optional[Any] = None) -> List[Dict[str, Any]]:
    """Ask the `thumbtext` model for a few cover candidates; drop any that break the size limits.

    Returns `[]` when no model answers, which the page shows as "write the words yourself" rather than an error:
    a cover can always be drawn from words the user typed. `complete` is the JSON request function, replaceable by
    tests (`complete(system, user, schema=..., ...)` -> `(data, meta)`).
    """
    count = max(1, min(3, int(count or 3)))
    ask = complete
    if ask is None:
        from ai import llm          # imported here so importing this module never needs the AI stack

        def ask(system: str, user: str, **kw: Any):
            return llm.complete_json("thumbtext", system, user, **kw)
    try:
        data, _meta = ask(_PLAN_SYSTEM, f"Episode brief: {brief}\nWrite {count} candidates.", json_mode=False, **PLAN_ASK)
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    plans = data.get("plans") if isinstance(data, dict) else []
    for item in (plans or [])[:count]:
        if not isinstance(item, dict):
            continue
        head, kick = _clean(item.get("headline", "")), _clean(item.get("kicker", ""))
        if not head or len(head) > HEADLINE_MAX or len(kick) > KICKER_MAX:
            continue
        out.append({"headline": head, "kicker": kick,
                    "accent": item.get("accent") if item.get("accent") in TONES else "anar"})
    return out
