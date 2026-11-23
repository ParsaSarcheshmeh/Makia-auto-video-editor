"""Words and numbers in a picture, set by code instead of painted by the image model.

An image model paints the *look* of writing: letters that are nearly letters, a calendar page that says "3I", Persian that
is not Persian. So the two jobs are split. The model paints the scene with the place for the writing left blank; this module
writes on it.

    1. plan()     The Auto Edit model reads what the picture is for (its subject, the sentence being spoken, the prompt) and
                  answers: does this picture only make sense with particular words or numbers in it? A calendar showing a
                  date, a price tag, a sign, an advert: yes. A bowl of soup: no, and nothing below happens.
                  When yes it also says what is written (in the language of the narration, each piece with its role: the big
                  number, the headline, a small label), on what surface (the calendar's page, the billboard, the tag), how it
                  should look (a display face or a plain one, a colour) and rewrites the prompt so the image model paints
                  that surface large, facing the viewer and completely empty.
    2. the image model paints that prompt. The usual judge still refuses a picture with any writing in it, so what gets
                  through really is blank.
    3. locate()   The blank surface is found in the painted picture: SlimSAM proposes every region, each is cut out and the
                  model is asked whether it is "the blank calendar page" (the same measured yes / no BG Replace uses to find
                  described things). The best region gives the box to write in, its tilt and its colour.
    4. draw()     The writing is set in that box by libass, the engine that draws the subtitles: Persian joins and runs right
                  to left, digits are Persian digits, the font is a real font. Sizes come from the box (the number as large as
                  fits, the label under it), the tilt follows the surface, and the ink is switched to dark or light when the
                  chosen colour would not stand out from the surface.

    When no blank surface can be found (the model painted none, or nothing scores as it), the writing still goes on, on a
    plate of its own drawn over the lower part of the picture: less elegant, always correct.

`letter(slot, picture)` does 3 and 4 for one finished picture; `plan` is called before painting. A slot that needs no writing
costs one short question and is otherwise untouched.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

FONTS = {"display": ("Lalezar", 0), "bold": ("Vazirmatn", 1), "plain": ("Vazirmatn", 0)}      # style name -> (font, bold flag)
ROLES = ("number", "headline", "label")
SURE = 0.6                  # how sure the model must be that a picture needs writing before any is planned
FOUND = 0.55                # ... and that a region is the blank surface
_PERSIAN_DIGITS = str.maketrans("0123456789٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹۰۱۲۳۴۵۶۷۸۹")
# Words in a prompt or subject that make the question worth asking at all. Without one of them, and without a digit, a picture
# is not asked about (most pictures are a thing on a plain background).
_HINTS = re.compile(r"\b(calendar|date|day|days|week|month|year|sign|signboard|billboard|poster|banner|advert\w*|label|tag|price|percent\w*|discount|sale|chart|graph|"
                    r"number|numbers|digit|clock|timer|countdown|scale|thermometer|menu|ticket|receipt|certificate|book cover|title|logo|screen|text|word|words|"
                    r"one|two|three|four|five|six|seven|eight|nine|ten|first|second|third|hundred|thousand|million)\b|\d|[۰-۹]", re.I)

_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "surface": {"type": "string", "maxLength": 40},
        "scene": {"type": "string", "maxLength": 400},
        "items": {"type": "array", "minItems": 1, "maxItems": 3, "items": {
            "type": "object",
            "properties": {"text": {"type": "string", "maxLength": 28}, "role": {"type": "string", "enum": list(ROLES)}},
            "required": ["text", "role"]}},
        "style": {"type": "string", "enum": list(FONTS)},
        "colour": {"type": "string", "pattern": "^#[0-9A-Fa-f]{6}$"},
    },
    "required": ["surface", "scene", "items", "style", "colour"],
}
_PLAN_SYSTEM = (
    "A picture is being made for a short educational video. An image model will paint it, but image models cannot write: any words or numbers in the picture are "
    "set afterwards by a program, on a blank surface the model leaves for them. Plan that.\n"
    "`surface`: the one thing in the picture the writing sits on, as a short English noun phrase (\"calendar page\", \"billboard\", \"price tag\", \"sign\").\n"
    "`scene`: the prompt for the image model, in English: the same subject, with that surface large, facing the viewer, near the middle, and completely blank and "
    "plain. Do not mention any word, number, letter or date in it.\n"
    "`items`: what is written, one to three pieces, each as short as possible, in the language of the narration (Persian narration: Persian words and Persian "
    "digits; a percentage keeps its sign). `role`: `number` for a figure that should be the biggest thing (a date, a count, a percentage), `headline` for the main words, `label` for a small "
    "word that goes with them (a unit, a month, \"days\"). Only what the narrator's sentence supports: never invent a date, a price or a brand.\n"
    "`style`: `display` for a heavy poster face (adverts, big numbers), `bold` for a clear strong face (signs, calendars), `plain` for small quiet writing.\n"
    "`colour`: the ink, as #RRGGBB, one that suits the surface (dark ink on a white page, white on a dark sign, red for a sale)."
)


def might_need(slot: Dict[str, Any]) -> bool:
    """Is it worth asking whether this picture needs writing? True when its subject, keyword, prompt or sentence mentions a number or
    a thing that carries writing."""
    return bool(_HINTS.search(" ".join(str(slot.get(k, "")) for k in ("concept", "prompt", "sentence_english", "keyword", "sentence_text"))))


def localise(text: str, language: str) -> str:
    """A piece of writing as it should be set: one line, and Persian digits and the Persian percent sign in a Persian video."""
    text = " ".join(str(text).split())
    return text.translate(_PERSIAN_DIGITS).replace("%", "٪") if language.startswith("fa") else text


def plan(slot: Dict[str, Any], language: str = "fa", ledger: Any = None) -> Optional[Dict[str, Any]]:
    """The lettering this picture needs, or None when it needs none (the usual case) or the model is unavailable.

    `{surface, scene, items: [{text, role}], style, colour, sure}`: `scene` replaces the slot's prompt for the image model."""
    from . import brain

    if not might_need(slot):
        return None
    state = (f"A picture for a video. Its subject: {slot.get('concept', '')}.\nThe narrator says (Persian): «{slot.get('sentence_text', '')}»"
             + (f" (in English: {slot['sentence_english']})" if slot.get("sentence_english") else "") + f"\nThe prompt for the image model: {slot.get('prompt', '')}")
    asked = brain.yes_no("lettering.needed", slot.get("id", ""), state,
                         "Would this picture be wrong or meaningless unless particular words or numbers could be read in it (a date on a calendar, a price, a count, a sign, an advert's headline)?",
                         ledger=ledger, language="en")
    if asked is None or asked.p_yes() < SURE:
        return None
    data, _ = brain.ask_json(_PLAN_SYSTEM, state, _PLAN_SCHEMA, temperature=0.2, max_tokens=400, language=language)
    if not isinstance(data, dict):
        return None
    items = [{"text": localise(i.get("text", ""), language), "role": i.get("role") if i.get("role") in ROLES else "headline"}
             for i in data.get("items") or [] if isinstance(i, dict) and str(i.get("text", "")).strip()]
    scene = " ".join(str(data.get("scene", "")).split())
    surface = " ".join(str(data.get("surface", "")).split())[:40]
    if not items or len(scene) < 12 or not surface:
        return None
    colour = str(data.get("colour", "#111111"))
    return {"surface": surface, "scene": scene, "items": items[:3], "style": data.get("style") if data.get("style") in FONTS else "bold",
            "colour": colour if re.fullmatch(r"#[0-9A-Fa-f]{6}", colour) else "#111111", "sure": round(asked.p_yes(), 3)}


def scene_prompt(lettering: Dict[str, Any]) -> str:
    """The prompt the image model gets for a picture that will be lettered: the planned scene, and the blankness said twice more."""
    return (f"{lettering['scene'].rstrip(' .')}. The {lettering['surface']} is completely blank, plain and empty, with nothing written or printed on it. "
            "No text, no letters, no numbers, no symbols anywhere in the picture")


def _rgb(colour: str) -> Tuple[int, int, int]:
    c = colour.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def _luma(rgb: Tuple[float, float, float]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def readable_ink(colour: str, surface_rgb: Tuple[float, float, float]) -> str:
    """The chosen ink, or near-black / near-white instead when it would not stand out from the surface it goes on (their
    brightness closer than 90 of 255: grey on grey, yellow on white)."""
    if abs(_luma(_rgb(colour)) - _luma(surface_rgb)) >= 90:
        return colour.upper()
    return "#151515" if _luma(surface_rgb) > 128 else "#F7F7F7"


def locate(picture: np.ndarray, surface: str) -> Optional[Dict[str, Any]]:
    """Where the blank surface is in a painted picture: `{box: (x0, y0, x1, y1), angle, colour, sure}` in picture pixels, or None.

    `box` is a rectangle that lies inside the surface (the region's bounding box pulled in until every edge is on the surface,
    then a margin), `angle` the surface's tilt in degrees (a calendar hanging slightly askew), `colour` its mean colour as
    (r, g, b)."""
    import cv2

    from . import backdrop_tune, brain

    sess: Dict[str, Any] = {"frame": picture, "candidates": None}
    sess["embed"], sess["pos"], sess["scale"] = backdrop_tune._embed(picture)
    scored: List[Tuple[float, np.ndarray]] = []
    for n, mask in enumerate(backdrop_tune.candidates(sess)):
        if not 0.03 <= float(mask.mean()) <= 0.75:        # too small to write on, or the whole picture
            continue
        # The plain backdrop of the picture is blank too, and the model says so. A surface is a thing IN the picture: a region
        # that runs along much of the picture's own edge is the backdrop.
        rim = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
        if float(rim.mean()) > 0.15:
            continue
        jpg = backdrop_tune._cut_out(picture, mask)
        d = brain.yes_no("lettering.surface", f"{surface}:{n}", "This is one object cut out of a picture; what surrounded it has been faded to grey.",
                         f"Is this object a blank {surface} with nothing written on it?", images=[jpg], language="en") if jpg else None
        scored.append((d.p_yes() if d else 0.0, mask))
    if not scored or max(p for p, _ in scored) < FOUND:
        return None
    # A corner or a half of the page is "a blank page" to the model as well. Of the regions it is about as sure of as its
    # surest one, the biggest is the whole surface.
    top = max(p for p, _ in scored)
    best_p, best = max(((p, m) for p, m in scored if p >= max(FOUND, top - 0.05)), key=lambda pm: float(pm[1].sum()))
    h, w = picture.shape[:2]
    m = (cv2.resize(best, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
    ys, xs = np.where(m > 0)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    for _ in range(400):                                # pull each side in until all of it lies on the surface
        moved = False
        if x1 - x0 < 16 or y1 - y0 < 16:
            break
        if m[y0, x0:x1].mean() < 0.97:
            y0, moved = y0 + 2, True
        if m[y1, x0:x1].mean() < 0.97:
            y1, moved = y1 - 2, True
        if m[y0:y1, x0].mean() < 0.97:
            x0, moved = x0 + 2, True
        if m[y0:y1, x1].mean() < 0.97:
            x1, moved = x1 - 2, True
        if not moved:
            break
    # ... and a margin inside that, as anyone writing on a page leaves one (it also keeps clear of a spiral binding or a frame
    # the region's outline took in).
    mx, my = int(0.07 * (x1 - x0)), int(0.07 * (y1 - y0))
    x0, x1, y0, y1 = x0 + mx, x1 - mx, y0 + my, y1 - my
    angle = tilt(m)
    inner = picture[y0:y1, x0:x1][m[y0:y1, x0:x1] > 0]
    colour = tuple(float(c) for c in inner.mean(axis=0)[::-1]) if inner.size else (255.0, 255.0, 255.0)
    return {"box": (x0, y0, x1, y1), "angle": angle, "colour": colour, "sure": round(best_p, 3)}


def tilt(mask: np.ndarray) -> float:
    """How far a surface leans, in degrees (positive: its right end is lower), from its top edge: the first surface pixel of
    every column across the middle three fifths of its width, with a straight line put through them. 0 for a lean under 4
    degrees (not worth turning the writing for) or over 20 (that is not a lean, the top edge was misread)."""
    cols = np.where(mask.any(axis=0))[0]
    if cols.size < 20:
        return 0.0
    lo, hi = cols[0] + int(0.2 * cols.size), cols[-1] - int(0.2 * cols.size)
    xs = np.arange(lo, hi + 1)
    xs = xs[mask[:, xs].any(axis=0)]
    if xs.size < 10:
        return 0.0
    tops = mask[:, xs].argmax(axis=0)
    slope = float(np.polyfit(xs.astype(np.float64), tops.astype(np.float64), 1)[0])
    angle = float(np.degrees(np.arctan(slope)))
    return angle if 4.0 <= abs(angle) <= 20.0 else 0.0


def _lines(items: List[Dict[str, str]]) -> List[Tuple[str, float]]:
    """The pieces in the order they are set, each with its share of the box's height: a number takes most of it, a headline a
    good part, a label a strip."""
    weight = {"number": 3.0, "headline": 1.7, "label": 1.0}
    order = sorted(items, key=lambda i: {"headline": 0, "number": 1, "label": 2}[i["role"]])
    total = sum(weight[i["role"]] for i in order)
    return [(i["text"], weight[i["role"]] / total) for i in order]


def draw(picture: Path, out: Path, items: List[Dict[str, str]], box: Tuple[int, int, int, int], *, style: str = "bold", colour: str = "#111111",
         angle: float = 0.0, plate: Optional[str] = None) -> Path:
    """Set the writing into `box` of the picture and save it as `out`.

    Each piece gets a band of the box (see `_lines`) and is made as large as fits that band in both directions: its width is
    asked of libass itself (ass_engine.measure_words), so a wide word is not set too big. Everything is centred, turned by
    `angle`, and drawn by ffmpeg's `ass` filter over the picture. `plate` (a colour) first draws a rounded panel behind the
    box, for a picture that has no surface of its own to write on."""
    import ass_engine

    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(picture)],
                          capture_output=True, text=True, timeout=30).stdout.strip().split(",")
    w, h = int(size[0]), int(size[1])
    x0, y0, x1, y1 = box
    bw, bh = max(8, x1 - x0), max(8, y1 - y0)
    font, bold = FONTS.get(style, FONTS["bold"])
    rtl = any(ass_engine.is_rtl(i["text"]) for i in items)
    rows = [(ass_engine.bidi_word(t, rtl), share) for t, share in _lines(items)]
    ass_engine.measure_words([(t, font, bold) for t, _ in rows])
    r, g, b = _rgb(colour)
    ink = f"&H00{b:02X}{g:02X}{r:02X}&"
    events: List[str] = []
    if plate:
        pr, pg, pb = _rgb(plate)
        pad = int(0.06 * bw)
        events.append(f"Dialogue: 0,0:00:00.00,0:00:05.00,T,,0,0,0,,{{\\an7\\pos({x0 - pad},{y0 - pad})\\1c&H{pb:02X}{pg:02X}{pr:02X}&\\1a&H18&\\bord0\\shad0\\p1}}"
                      f"{ass_engine.make_box_path(bw + 2 * pad, bh + 2 * pad, 0.08 * min(bw, bh))}{{\\p0}}")
    top = y0 + 0.06 * bh
    usable = 0.88 * bh
    for text, share in rows:
        band = usable * share
        wide, _ = ass_engine.word_metrics(text, font, bold, 100.0)
        # libass sizes a font by its full line height, of which the letters themselves take roughly two thirds: a band holds a size
        # of about 1.25 times its own height. Width caps it at nine tenths of the box.
        fs = max(10.0, min(band * 1.25, 0.9 * bw / max(1.0, wide) * 100.0))
        events.append(f"Dialogue: 1,0:00:00.00,0:00:05.00,T,,0,0,0,,{{\\an5\\pos({(x0 + x1) / 2:.1f},{top + band / 2:.1f})\\org({(x0 + x1) / 2:.1f},{(y0 + y1) / 2:.1f})"
                      f"\\frz{-angle:.1f}\\fn{font}\\b{bold}\\fs{fs:.1f}\\1c{ink}\\bord0\\shad0}}{text}")
        top += band
    with tempfile.TemporaryDirectory() as tmp:
        ass = Path(tmp) / "letters.ass"
        ass.write_text(
            "[Script Info]\nScriptType: v4.00+\nWrapStyle: 2\n" + f"PlayResX: {w}\nPlayResY: {h}\nScaledBorderAndShadow: yes\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: T,{font},60,{ink},&H00000000&,&H00000000&,&H00000000&,{bold},0,0,0,100,100,0,0,1,0,0,5,0,0,0,1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n" + "\n".join(events) + "\n", encoding="utf-8")
        esc = lambda q: str(q).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")  # noqa: E731
        target = out if out != picture else Path(tmp) / ("lettered" + picture.suffix)
        proc = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(picture), "-vf", f"ass=filename='{esc(ass)}':fontsdir='{esc(ass_engine._FONTS_DIR)}'", "-frames:v", "1", str(target)],
                              capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not target.is_file():
            raise RuntimeError("The writing could not be drawn: " + proc.stderr[-300:])
        if target != out:
            out.write_bytes(target.read_bytes())
    return out


def letter(lettering: Dict[str, Any], picture: Path, out: Optional[Path] = None) -> Dict[str, Any]:
    """Write a planned lettering onto a finished picture (in place unless `out` is given). Returns what was done:
    `{items, on: "surface" | "plate", box, angle, colour, sure}`."""
    import cv2

    img = cv2.imread(str(picture), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read {picture}")
    h, w = img.shape[:2]
    found = locate(img, lettering["surface"])
    if found:
        ink = readable_ink(lettering["colour"], found["colour"])
        draw(picture, out or picture, lettering["items"], found["box"], style=lettering["style"], colour=ink, angle=found["angle"])
        return {"items": lettering["items"], "on": "surface", "box": list(found["box"]), "angle": round(found["angle"], 1), "colour": ink, "sure": found["sure"]}
    # No surface to write on: a panel of our own across the lower third, light with dark ink.
    box = (int(0.14 * w), int(0.62 * h), int(0.86 * w), int(0.9 * h))
    ink = readable_ink(lettering["colour"], (250.0, 250.0, 250.0))
    draw(picture, out or picture, lettering["items"], box, style=lettering["style"], colour=ink, plate="#FAFAFA")
    return {"items": lettering["items"], "on": "plate", "box": list(box), "angle": 0.0, "colour": ink, "sure": 0.0}
