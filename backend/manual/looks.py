"""A custom look for one subtitle, described in words.

A "look" is a handful of preset fields (colours, font, outline, glow, a pill behind the spoken word, a
plate behind the whole line, a bar under it, the animation, the position) stored on a caption as
`caption["look"]`. The renderer lays it over the global style for that caption only (see
`ass_engine._Look`), so one line can look different without touching the rest.

Making one from a sentence ("neon pink, glowing, on a dark panel") goes like this:

    1. The small model proposes three different looks as JSON that must fit a schema; if no model is
       available, a keyword reader builds three from colour and style words (English and Persian).
    2. Code cleans every field (types, ranges, colours, fonts that can draw the language).
    3. Code fixes what a small model gets wrong most: text that cannot be read against the video, or an
       active-word colour that vanishes into its own glow.
    4. The exact renderer (libass, the same engine that burns the final video) draws the line over the
       real frame, so the preview is what the export will show.
    5. The model looks at that picture and says whether it fits the description. If none fit, it is asked
       once more, told what went wrong.

Nothing here changes the project: the studio gets variants back and the person picks.
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ass_engine import AssEngine, is_rtl
from auto import brain
from auto.decisions import Ledger
from media_geometry import display_size

Progress = Optional[Callable[[float, str], None]]

FONTS_RTL = ["Vazirmatn", "Lalezar"]                     # the faces that can draw Persian and Arabic
FONTS_ALL = FONTS_RTL + ["Anton", "Bebas Neue", "Montserrat"]
ANIMATIONS = ["shifting_box", "bouncy_pop", "karaoke_fill", "hormozi_flash", "mrbeast", "ali_abdaal", "neon_glow", "underline",
              "typewriter", "tilt_3d", "cinematic", "pastel", "comic", "glow_wave", "single_word"]
MIN_CONTRAST = 3.0                                       # WCAG's bar for large text; subtitles are large

# field -> (kind, *limits). kind: color | optcolor | num | bool | enum
FIELDS: Dict[str, Tuple[Any, ...]] = {
    "font_family": ("enum", FONTS_ALL), "font_weight": ("enum", ["Regular", "Bold", "Black"]), "font_size": ("num", 48, 130),
    "important_font_family": ("enum", FONTS_ALL), "important_font_size": ("num", 48, 170),
    "primary_color": ("color",), "active_color": ("color",), "important_color": ("color",),
    "outline_color": ("color",), "outline_width": ("num", 0, 10), "shadow_color": ("color",), "shadow_size": ("num", 0, 10),
    "glow_color": ("optcolor",), "glow_strength": ("num", 0, 16),
    "box_enabled": ("bool",), "box_color": ("color",), "box_active_text_color": ("color",), "box_important_color": ("color",),
    "box_opacity": ("num", 0, 1), "box_corner_radius": ("num", 0, 60), "box_padding_x": ("num", 0, 60), "box_padding_y": ("num", 0, 40),
    "plate_enabled": ("bool",), "plate_color": ("color",), "plate_opacity": ("num", 0, 1), "plate_radius": ("num", 0, 80),
    "plate_padding_x": ("num", 0, 120), "plate_padding_y": ("num", 0, 80), "plate_border_color": ("color",), "plate_border_width": ("num", 0, 12),
    "accent_enabled": ("bool",), "accent_color": ("color",), "accent_height": ("num", 2, 24),
    "animation_type": ("enum", ANIMATIONS), "pop_scale": ("num", 1.0, 1.5),
    "position_from_bottom_pct": ("num", 8, 85), "max_words_per_line": ("num", 1, 6), "line_spacing": ("num", 0.8, 2.0),
    "word_spacing": ("num", 0, 60), "text_transform": ("enum", ["none", "uppercase", "capitalize"]),
    "horizontal_align": ("enum", ["left", "center", "right"]), "emoji_enabled": ("bool",),
}
_INT_FIELDS = {"font_size", "important_font_size", "max_words_per_line"}
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")

COLOR_WORDS: Dict[str, str] = {
    "white": "#FFFFFF", "سفید": "#FFFFFF", "black": "#000000", "مشکی": "#000000", "سیاه": "#000000", "red": "#FF2D4B", "قرمز": "#FF2D4B",
    "yellow": "#FFE600", "زرد": "#FFE600", "gold": "#FFC107", "golden": "#FFC107", "طلایی": "#FFC107", "orange": "#FF8A00", "نارنجی": "#FF8A00",
    "green": "#22E06B", "سبز": "#22E06B", "blue": "#2F80FF", "آبی": "#2F80FF", "cyan": "#00E5FF", "turquoise": "#00E5FF", "فیروزه": "#00E5FF",
    "purple": "#9B5CFF", "violet": "#9B5CFF", "بنفش": "#9B5CFF", "pink": "#FF4FA3", "صورتی": "#FF4FA3", "gray": "#9CA3AF", "grey": "#9CA3AF",
    "خاکستری": "#9CA3AF", "silver": "#D1D5DB", "نقره": "#D1D5DB", "cream": "#FFF3D6", "کرم": "#FFF3D6", "navy": "#0B1F44", "سرمه": "#0B1F44",
    "brown": "#8B5A2B", "قهوه": "#8B5A2B", "lime": "#B6FF00", "teal": "#14B8A6", "mint": "#7DF9C6", "نعنایی": "#7DF9C6",
}


# ─────────────────────────────────────────────────────────────
# Cleaning
# ─────────────────────────────────────────────────────────────
def _color(value: Any) -> Optional[str]:
    """`#RRGGBB` from `#RGB`, `RRGGBB` or a colour word; None when it is nothing recognisable."""
    text = str(value or "").strip()
    if text.lower() in COLOR_WORDS:
        return COLOR_WORDS[text.lower()]
    text = text.lstrip("#")
    if len(text) == 3 and re.fullmatch(r"[0-9a-fA-F]{3}", text):
        text = "".join(ch * 2 for ch in text)
    return "#" + text.upper() if re.fullmatch(r"[0-9a-fA-F]{6}", text) else None


def clean(raw: Any, rtl: bool = False) -> Dict[str, Any]:
    """Keep only known fields, coerced and clamped. With `rtl`, faces that cannot draw Persian are dropped.

    A field that is missing or unusable is left out (not defaulted), so the look stays a *difference*
    from the global style and everything it does not mention keeps following that style.
    """
    out: Dict[str, Any] = {}
    if not isinstance(raw, dict):
        return out
    for key, spec in FIELDS.items():
        if key not in raw:
            continue
        value, kind = raw[key], spec[0]
        if kind == "color":
            value = _color(value)
            if value:
                out[key] = value
        elif kind == "optcolor":
            out[key] = _color(value) if value not in (None, "", False) else None
        elif kind == "num":
            try:
                number = min(max(float(value), spec[1]), spec[2])
            except (TypeError, ValueError):
                continue
            out[key] = int(round(number)) if key in _INT_FIELDS else round(number, 2)
        elif kind == "bool":
            out[key] = bool(value)
        elif kind == "enum" and value in spec[1]:
            out[key] = value
    if "glow_strength" in out and out["glow_strength"] <= 0:
        out["glow_color"] = None
    if rtl:
        for key in ("font_family", "important_font_family"):
            if out.get(key) not in (None, *FONTS_RTL):
                del out[key]
    return out


def merged(base: Dict[str, Any], look: Dict[str, Any]) -> Dict[str, Any]:
    """The preset the renderer uses for a caption with this look."""
    return {**base, **look}


# ─────────────────────────────────────────────────────────────
# Colour maths
# ─────────────────────────────────────────────────────────────
def luminance(hex_color: str) -> float:
    """Relative luminance 0..1 (WCAG)."""
    c = _color(hex_color) or "#000000"
    chan = [int(c[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    lin = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in chan]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def ratio(a: float, b: float) -> float:
    """Contrast ratio of two luminances, 1..21."""
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def _contrasting(lum: float) -> str:
    return "#FFFFFF" if ratio(1.0, lum) >= ratio(0.0, lum) else "#000000"


def _mix_lum(top: float, below: float, alpha: float) -> float:
    return top * alpha + below * (1.0 - alpha)


def readability(preset: Dict[str, Any], backdrop: float) -> Dict[str, float]:
    """How well the spoken word and the waiting words stand out, as contrast ratios.

    `backdrop` is the luminance of the video behind the line. A plate hides it (partly, by its opacity); an
    outline gives the letters their own edge, so the better of the two counts.
    """
    ground = backdrop
    if preset.get("plate_enabled"):
        ground = _mix_lum(luminance(preset.get("plate_color", "#000000")), backdrop, float(preset.get("plate_opacity", 0.6)))
    outline = luminance(preset.get("outline_color", "#000000")) if float(preset.get("outline_width", 0)) >= 2.5 else None

    def against(color: str, local: float) -> float:
        best = ratio(luminance(color), local)
        return max(best, ratio(luminance(color), outline)) if outline is not None else best

    waiting = against(preset.get("primary_color", "#FFFFFF"), ground)
    if preset.get("box_enabled"):
        spoken = ratio(luminance(preset.get("box_active_text_color", "#000000")), luminance(preset.get("box_color", "#FFE600")))
    else:
        spoken = against(preset.get("active_color", "#FFE600"), ground)
    return {"waiting": round(waiting, 2), "spoken": round(spoken, 2)}


def repair(look: Dict[str, Any], base: Dict[str, Any], backdrop: float) -> Tuple[Dict[str, Any], List[str]]:
    """Make the look readable without changing its character. Returns (look, what was changed).

    Order matters, and each step is the smallest change that works: a darker/lighter outline first, then
    the colour of the letters, then a panel behind the line as the last resort.
    """
    look = dict(look)
    notes: List[str] = []
    full = merged(base, look)

    if full.get("box_enabled"):
        if ratio(luminance(full.get("box_active_text_color", "#000000")), luminance(full.get("box_color", "#FFE600"))) < 4.5:
            look["box_active_text_color"] = _contrasting(luminance(full.get("box_color", "#FFE600")))
            notes.append("changed the text colour on the pill so it can be read")
    elif full.get("glow_color") and abs(luminance(full.get("active_color", "#FFE600")) - luminance(full["glow_color"])) < 0.25:
        look["active_color"] = "#FFFFFF" if luminance(full["glow_color"]) < 0.6 else "#000000"
        notes.append("kept the spoken word apart from its glow")

    full = merged(base, look)
    if readability(full, backdrop)["waiting"] < MIN_CONTRAST:
        text_lum = luminance(full.get("primary_color", "#FFFFFF"))
        look["outline_color"] = _contrasting(text_lum)
        look["outline_width"] = max(float(full.get("outline_width", 0)), 4.0)
        notes.append("added an outline to the text")
        full = merged(base, look)
    if readability(full, backdrop)["waiting"] < MIN_CONTRAST:
        look["primary_color"] = _contrasting(backdrop if not full.get("plate_enabled") else luminance(full.get("plate_color", "#000000")))
        notes.append("changed the text colour")
        full = merged(base, look)
    if readability(full, backdrop)["waiting"] < MIN_CONTRAST:
        look.update({"plate_enabled": True, "plate_color": "#000000" if luminance(look["primary_color"]) > 0.5 else "#FFFFFF", "plate_opacity": 0.7})
        notes.append("put the text on a panel")
        full = merged(base, look)
    if not full.get("box_enabled") and readability(full, backdrop)["spoken"] < MIN_CONTRAST:
        look["active_color"] = _contrasting(backdrop if not full.get("plate_enabled") else luminance(full.get("plate_color", "#000000")))
        notes.append("changed the spoken word's colour")
    return look, notes


# ─────────────────────────────────────────────────────────────
# Drawing the real thing
# ─────────────────────────────────────────────────────────────
def frame_size(video: Path) -> Tuple[int, int]:
    """Width and height of the picture as it is shown (a turned phone video is portrait)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation:stream_tags=rotate",
                          "-of", "json", str(video)], capture_output=True, text=True, timeout=30, check=True).stdout
    return display_size((json.loads(out).get("streams") or [{}])[0])


def _band(width: int, height: int, preset: Dict[str, Any], lines: int) -> Tuple[int, int]:
    """(top, height) in pixels of the strip of the frame the subtitle occupies, with room for decoration."""
    centre = height * (1.0 - float(preset.get("position_from_bottom_pct", 13.0)) / 100.0)
    half = height * (0.07 + 0.045 * max(1, lines))
    top = int(max(0, min(height - 2 * half, centre - half)))
    return top, int(min(height - top, 2 * half))


def backdrop_luminance(video: Path, at: float, width: int, height: int, preset: Dict[str, Any]) -> float:
    """Luminance 0..1 of the video behind the subtitle (no subtitles drawn)."""
    top, band = _band(width, height, preset, 2)
    proc = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, at):.3f}", "-i", str(video), "-frames:v", "1", "-vf",
                           f"crop=iw:{band}:0:{top},scale=96:-2,format=gray", "-f", "rawvideo", "-"], capture_output=True, timeout=60)
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    if raw.size == 0:
        return 0.3
    lin = (raw.astype(np.float32) / 255.0) ** 2.2
    return float(lin.mean())


def draw(video: Path, caption: Dict[str, Any], base: Dict[str, Any], look: Dict[str, Any], at: float, fonts_dir: Path, out: Path,
         *, size: Optional[Tuple[int, int]] = None, width_out: int = 720) -> Path:
    """The caption with this look over the real frame at `at` seconds, cropped to the subtitle strip (a JPEG).

    The ASS file is written for the frame's true size and burned by the same libass filter the export
    uses. `-copyts` keeps the video's own clock, so the ASS times are the caption's own times.
    """
    width, height = size or frame_size(video)
    cap = {**caption, "look": look}
    ass = out.with_suffix(".ass")
    AssEngine(width, height, 30.0).generate([cap], base, ass)
    full = merged(base, look)
    lines = max(1, -(-len(caption.get("words") or [1]) // max(1, int(full.get("max_words_per_line", 4)))))
    top, band = _band(width, height, full, lines)

    def esc(p: Path) -> str:
        return str(p).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace(",", "\\,").replace("[", "\\[").replace("]", "\\]")

    vf = f"subtitles=filename='{esc(ass)}':fontsdir='{esc(fonts_dir)}',crop=iw:{band}:0:{top},scale={width_out}:-2"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, at):.3f}", "-copyts", "-i", str(video), "-vf", vf, "-frames:v", "1", "-q:v", "3", str(out)],
                       capture_output=True, timeout=120, check=True)
    finally:
        ass.unlink(missing_ok=True)
    return out


def moment_in(caption: Dict[str, Any]) -> float:
    """A time inside the caption that shows a highlighted word being spoken when there is one, else the middle."""
    words = caption.get("words") or []
    pick = next((w for w in words if w.get("is_important")), None) or (words[len(words) // 2] if words else None)
    if pick:
        return (float(pick["start"]) + float(pick["end"])) / 2.0
    return (float(caption["start"]) + float(caption["end"])) / 2.0


# ─────────────────────────────────────────────────────────────
# What the person asked for, read by code
# ─────────────────────────────────────────────────────────────
ROLE_WORDS: Dict[str, set] = {
    "panel": {"panel", "plate", "background", "backdrop", "پنل", "زمینه", "بک", "گراند", "نوار"},
    "pill": {"pill", "box", "highlight", "highlighted", "کادر", "جعبه", "هایلایت", "باکس"},
    "outline": {"outline", "stroke", "حاشیه", "دورخط", "کانتور", "دور"},
    "glow": {"glow", "glowing", "neon", "halo", "درخشان", "درخشش", "نئون", "نور", "درخشنده"},
    "bar": {"bar", "underline", "underlined", "زیرخط", "خط"},
}
SHAPE_WORDS = {"panel": ROLE_WORDS["panel"], "pill": ROLE_WORDS["pill"], "glow": ROLE_WORDS["glow"], "bar": ROLE_WORDS["bar"], "outline": ROLE_WORDS["outline"]}


def _words(description: str) -> List[str]:
    text = description.lower().replace("ي", "ی").replace("ك", "ک").replace("‌", " ")
    return re.findall(r"[a-z]+|[؀-ۿ]+", text)


def parse_intent(description: str) -> Dict[str, Any]:
    """The things the description names outright, so code can make sure they are in every look.

    Returns {colors: {role: hex}, glow, panel (None|dark|light|tinted), pill, bar, outline, size (None|small|large),
    caps, position (None|low|middle|high), motion (None|calm|pop|bounce|neon|typewriter|comic|flash)}. A colour word is given to the role noun
    next to it ("pink panel", "کادر صورتی"); a colour with no noun beside it colours the text.
    """
    words = _words(description)
    joined = " ".join(words)

    def has(*keys: str) -> bool:
        """A phrase is looked for as text; a single word must be a whole word, or (from 4 letters) the start of one ("glow" finds "glowing")."""
        return any((k in joined) if " " in k else any(w == k or (len(k) >= 4 and w.startswith(k)) for w in words) for k in keys)

    colors: Dict[str, str] = {}
    for i, w in enumerate(words):
        hexv = COLOR_WORDS.get(w)
        if not hexv:
            continue
        near = words[max(0, i - 2): i] + words[i + 1: i + 3]
        role = next((r for r, nouns in ROLE_WORDS.items() if any(n in near for n in nouns)), "text")
        colors.setdefault(role, hexv)
    panel = None
    if has("panel", "plate", "background", "backdrop", "پنل", "زمینه", "بک گراند"):
        panel = "light" if has("light panel", "white panel", "white background", "پنل سفید", "زمینه سفید") else ("tinted" if "panel" in colors else "dark")
    return {
        "colors": colors, "glow": has("glow", "neon", "halo", "درخش", "نئون", "نور"), "panel": panel,
        "pill": has("pill", "highlight", "box", "کادر", "جعبه", "هایلایت", "باکس"), "bar": has("underline", "زیرخط", "خط زیر", "bar"),
        "outline": has("outline", "stroke", "حاشیه", "دورخط", "کانتور"),
        "size": "large" if has("big", "large", "huge", "bold", "بزرگ", "درشت", "پررنگ") else ("small" if has("small", "tiny", "subtle", "کوچک", "ریز") else None),
        "caps": has("uppercase", "caps", "capital", "حروف بزرگ"),
        "position": "high" if has("top", "بالا") else ("middle" if has("middle", "center", "centre", "وسط") else ("low" if has("bottom", "پایین") else None)),
        "motion": next((m for m, keys in {"neon": ("neon", "نئون"), "typewriter": ("typewriter", "type writer", "تایپ"), "comic": ("comic", "کمیک", "cartoon"),
                                          "bounce": ("bounce", "bouncy", "جهش", "پرش"), "flash": ("flash", "snap", "فلش"),
                                          "calm": ("calm", "cinematic", "smooth", "آرام", "سینمایی"), "pop": ("pop",)}.items() if has(*keys)), None),
    }


# ─────────────────────────────────────────────────────────────
# A recipe is a design in a few plain choices; code turns it into numbers
# ─────────────────────────────────────────────────────────────
FONT_RECIPES = {"clean": ("Vazirmatn", "Bold"), "bold": ("Vazirmatn", "Black"), "display": ("Lalezar", "Bold")}
SIZES = {"small": 66, "medium": 78, "large": 92, "huge": 108}
MOTIONS = {"calm": "cinematic", "pop": "shifting_box", "bounce": "bouncy_pop", "neon": "neon_glow", "typewriter": "typewriter", "comic": "comic",
           "cinematic": "cinematic", "flash": "hormozi_flash"}
PLACES = {"low": 8, "normal": 13, "middle": 40, "high": 62}
_LEVEL = ("none", "soft", "strong")


def to_look(recipe: Dict[str, Any], rtl: bool) -> Dict[str, Any]:
    """The numbers for a recipe. Every choice has a fixed, tested meaning, so the model never has to guess a pixel size."""
    r = recipe
    accent = _color(r.get("accent_color")) or "#FFE600"
    text = _color(r.get("text_color")) or "#FFFFFF"
    spoken = _color(r.get("spoken_color")) or text
    face, weight = FONT_RECIPES.get(str(r.get("font")), FONT_RECIPES["bold"])
    size = SIZES.get(str(r.get("size")), 78)
    look: Dict[str, Any] = {
        "font_family": face, "font_weight": weight, "font_size": size, "important_font_family": "Lalezar", "important_font_size": round(size * 1.15),
        "primary_color": text, "active_color": spoken, "important_color": accent,
        "animation_type": MOTIONS.get(str(r.get("motion")), "shifting_box"),
    }
    if r.get("position") in PLACES:
        look["position_from_bottom_pct"] = PLACES[r["position"]]
    if r.get("caps"):
        look["text_transform"] = "uppercase"
    outline = str(r.get("outline", "thin"))
    look["outline_width"] = {"none": 0, "thin": 2.5, "thick": 5}.get(outline, 2.5)
    look["outline_color"] = _color(r.get("outline_color")) or "#000000"
    look["shadow_size"] = 2 if outline != "none" else 0
    glow = str(r.get("glow", "none"))
    look["glow_strength"] = {"none": 0, "soft": 6, "strong": 12}.get(glow, 0)
    look["glow_color"] = (_color(r.get("glow_color")) or accent) if glow in ("soft", "strong") else None
    pill = str(r.get("pill", "none"))
    look["box_enabled"] = pill in ("solid", "soft")
    if look["box_enabled"]:
        look.update({"box_color": accent, "box_opacity": 1.0 if pill == "solid" else 0.85, "box_corner_radius": 10 if pill == "solid" else 22,
                     "box_active_text_color": _contrasting(luminance(accent)), "box_important_color": accent})
    panel = str(r.get("panel", "none"))
    look["plate_enabled"] = panel in ("dark", "light", "tinted")
    if look["plate_enabled"]:
        base_color = {"dark": "#0B1020", "light": "#F8FAFC"}.get(panel) or _color(r.get("panel_color")) or "#101828"
        look.update({"plate_color": _color(r.get("panel_color")) if panel == "tinted" and _color(r.get("panel_color")) else base_color,
                     "plate_opacity": 0.8 if panel != "tinted" else 0.72, "plate_radius": 30, "plate_padding_x": 40, "plate_padding_y": 22})
        border = str(r.get("panel_border", "none"))
        look["plate_border_width"] = {"none": 0, "thin": 2.5, "thick": 5}.get(border, 0)
        look["plate_border_color"] = accent
        if panel == "light" and not look["box_enabled"]:        # light text on a light panel cannot be read
            look["primary_color"], look["active_color"] = "#111827", text if luminance(text) < 0.4 else "#111827"
    look["accent_enabled"] = bool(r.get("bar"))
    look["accent_color"] = accent
    if look["box_enabled"] and look["animation_type"] in ("neon_glow", "glow_wave"):   # these blur the spoken word, which smears text on a pill
        look["animation_type"] = "shifting_box"
    return clean(look, rtl)


def enforce(recipe: Dict[str, Any], intent: Dict[str, Any]) -> Dict[str, Any]:
    """Put everything the person named outright into the recipe, whatever the model proposed.

    A small model drifts: it forgets the glow, picks its own colour. Words in the description are
    requirements, so they win over the model's taste; everything unnamed stays the model's choice.
    """
    r = dict(recipe)
    colors: Dict[str, str] = intent["colors"]
    if "text" in colors:
        r["text_color"] = r["spoken_color"] = colors["text"]
        r.setdefault("accent_color", colors["text"])
    if "pill" in colors:
        r["accent_color"], r["pill"] = colors["pill"], r.get("pill") if r.get("pill") in ("solid", "soft") else "solid"
    if "bar" in colors:
        r["bar"], r["accent_color"] = True, colors["bar"]
    if "outline" in colors:
        r["outline_color"], r["outline"] = colors["outline"], r.get("outline") if r.get("outline") in ("thin", "thick") else "thick"
    if intent["glow"]:
        r["glow"] = r.get("glow") if r.get("glow") in ("soft", "strong") else "strong"
        r["glow_color"] = colors.get("glow") or colors.get("text") or r.get("glow_color") or r.get("accent_color")
        if r.get("pill") not in ("solid", "soft") and not intent["pill"]:
            r.setdefault("motion", "neon")
    if "glow" in colors:
        r["glow_color"] = colors["glow"]
    if intent["panel"]:
        r["panel"] = intent["panel"]
        if "panel" in colors:
            r["panel"], r["panel_color"] = "tinted", colors["panel"]
        if r.get("panel_border") not in ("thin", "thick"):
            r["panel_border"] = "thin"
    if intent["pill"] and r.get("pill") not in ("solid", "soft"):
        r["pill"] = "solid"
    if intent["bar"]:
        r["bar"] = True
    if intent["outline"] and r.get("outline") not in ("thin", "thick"):
        r["outline"] = "thick"
    if intent["size"]:
        r["size"] = {"large": "large", "small": "small"}[intent["size"]]
    if intent["caps"]:
        r["caps"] = True
    if intent["position"]:
        r["position"] = intent["position"]
    if intent["motion"]:
        r["motion"] = intent["motion"]
    return r


def recipes_from_intent(intent: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Three recipes from the description alone (no model): as asked, bolder, calmer. `enforce` is applied by the caller."""
    accent = intent["colors"].get("text") or "#FFE600"
    plain = {"name": "As described", "text_color": "#FFFFFF", "spoken_color": accent if "text" in intent["colors"] else "#FFE600", "accent_color": accent,
             "outline": "thin", "glow": "none", "pill": "none", "panel": "none", "bar": False, "font": "bold", "size": "medium", "motion": "pop"}
    bolder = dict(plain, name="Bolder", font="display", size="large", outline="thick", pill="solid", bar=True, motion="bounce")
    calmer = dict(plain, name="Calmer", font="clean", size="small", outline="thin", panel="dark", panel_border="none", motion="calm")
    return [plain, bolder, calmer]


_COLOR = {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"}
_EXAMPLE = {"name": "Neon night", "text_color": "#FFFFFF", "spoken_color": "#00E5FF", "accent_color": "#00E5FF", "outline": "thin", "outline_color": "#05080F",
            "glow": "strong", "glow_color": "#00E5FF", "pill": "none", "panel": "dark", "panel_color": "#0B1020", "panel_border": "thin", "bar": True,
            "font": "display", "size": "large", "motion": "neon"}


def _schema() -> Dict[str, Any]:
    enum = lambda *v: {"enum": list(v)}
    props = {"name": {"type": "string", "maxLength": 28}, "text_color": _COLOR, "spoken_color": _COLOR, "accent_color": _COLOR, "outline": enum("none", "thin", "thick"),
             "outline_color": _COLOR, "glow": enum(*_LEVEL), "glow_color": _COLOR, "pill": enum("none", "solid", "soft"), "panel": enum("none", "dark", "light", "tinted"),
             "panel_color": _COLOR, "panel_border": enum("none", "thin", "thick"), "bar": {"type": "boolean"}, "font": enum(*FONT_RECIPES), "size": enum(*SIZES),
             "motion": enum(*MOTIONS)}
    one = {"type": "object", "properties": props, "required": list(props)}
    return {"type": "object", "properties": {"looks": {"type": "array", "minItems": 3, "maxItems": 3, "items": one}}, "required": ["looks"]}


def ask(description: str, caption_text: str, frame: Optional[bytes], language: str, rtl: bool, feedback: str = "") -> Optional[List[Dict[str, Any]]]:
    """Three recipes from the model, or None when there is no model or it answered badly."""
    system = (
        "You design subtitle looks for short vertical videos. Reply with JSON only: {\"looks\": [three looks]}. Each look is a few plain choices: "
        "text_color (words waiting), spoken_color (the word being spoken), accent_color (emphasis, pill, panel border, bar), outline (none/thin/thick) with outline_color, "
        "glow (none/soft/strong, a halo around the letters) with glow_color, pill (none/solid/soft, a coloured shape behind the spoken word), "
        "panel (none/dark/light/tinted, a panel behind the whole line) with panel_color and panel_border (none/thin/thick), bar (an underline bar), "
        "font (clean/bold/display), size (small/medium/large/huge), motion (calm/pop/bounce/neon/typewriter/comic/cinematic/flash). "
        "All colours are #RRGGBB. Do what the description says, using exactly the colours and effects it names. The three looks must differ clearly: "
        "one faithful and calm, one bold and loud, one playful. Text must stay easy to read on the picture you are shown: on a bright picture use dark outlines or a dark panel. "
        f"Example of one look: {json.dumps(_EXAMPLE)}"
    )
    user = f"Description: {description}\nSubtitle text: {caption_text}{(chr(10) + feedback) if feedback else ''}"
    data, _meta = brain.ask_json(system, user, _schema(), images=[frame] if frame else None, temperature=0.7, max_tokens=1700, language=language)
    items = data.get("looks") if isinstance(data, dict) else None
    return [x for x in items if isinstance(x, dict)] if isinstance(items, list) and items else None


# ─────────────────────────────────────────────────────────────
# The whole job
# ─────────────────────────────────────────────────────────────
def questions(intent: Dict[str, Any], description: str) -> List[Tuple[str, str]]:
    """Plain yes/no questions about the drawn picture, one per thing the description names (key, question)."""
    qs: List[Tuple[str, str]] = []
    names = {v: k for k, v in COLOR_WORDS.items() if k.isascii()}
    if intent["colors"].get("text"):
        qs.append(("colour", f"Is the subtitle text {names.get(intent['colors']['text'], 'that colour')}?"))
    if intent["glow"]:
        qs.append(("glow", "Does the subtitle text have a glowing halo around the letters?"))
    if intent["panel"]:
        qs.append(("panel", "Is there a panel or darker shape behind the whole subtitle line?"))
    if intent["pill"]:
        qs.append(("pill", "Is the spoken word on a coloured shape or highlight?"))
    if intent["bar"]:
        qs.append(("bar", "Is there a line or bar under the subtitle?"))
    if not qs:
        qs.append(("match", f"Does the subtitle look like this description: «{description}»?"))
    return qs


def design(video: Path, caption: Dict[str, Any], base: Dict[str, Any], description: str, *, at: Optional[float], language: str, fonts_dir: Path,
           out_dir: Path, ledger: Optional[Ledger] = None, progress: Progress = None) -> Dict[str, Any]:
    """Three checked, drawn variants for one caption. See the module docstring for the steps.

    Returns {variants: [{name, look, notes, preview, readability, checks, match, score}], engine, backdrop, moment}.
    `checks` maps each thing the description named to the model's probability that the drawn line has it;
    `match` is their mean (None without a model).
    """
    say = lambda f, m: progress and progress(f, m)
    ledger = ledger or Ledger()
    description = " ".join(description.split())[:300]
    if not description:
        raise ValueError("Describe the look you want")
    rtl = is_rtl(caption.get("text", ""))
    when = at if at is not None else moment_in(caption)
    size = frame_size(video)
    backdrop = backdrop_luminance(video, when, size[0], size[1], base)
    out_dir.mkdir(parents=True, exist_ok=True)
    ready = bool(brain.available(language).get("ok"))
    intent = parse_intent(description)
    asked = questions(intent, description)

    from ai import frames as ai_frames
    frame = ai_frames.grab(video, when, max_side=640) if ready else None

    def build(recipes: List[Dict[str, Any]], step: Tuple[float, float]) -> List[Dict[str, Any]]:
        made: List[Dict[str, Any]] = []
        for n, recipe in enumerate(recipes[:3]):
            say(step[0] + (step[1] - step[0]) * n / 3.0, f"drawing look {n + 1} of 3")
            look, notes = repair(to_look(enforce(recipe, intent), rtl), base, backdrop)
            path = out_dir / f"look_{uuid.uuid4().hex[:10]}.jpg"
            draw(video, caption, base, look, when, fonts_dir, path, size=size)
            made.append({"name": str(recipe.get("name") or f"Look {n + 1}")[:28], "look": look, "notes": notes, "preview": str(path),
                         "readability": readability(merged(base, look), backdrop), "checks": {}, "match": None})
        return made

    def judge(variants: List[Dict[str, Any]], step: Tuple[float, float]) -> None:
        if not ready:
            return
        for n, v in enumerate(variants):
            say(step[0] + (step[1] - step[0]) * n / max(1, len(variants)), f"checking look {n + 1} of {len(variants)}")
            jpg = Path(v["preview"]).read_bytes()
            for key, question in asked:
                d = brain.yes_no(f"look.{key}", caption.get("id", ""), "Look at this strip of a video frame. It shows one subtitle line.", question,
                                 ledger=ledger, images=[jpg], language=language)
                if d is not None:
                    v["checks"][key] = round(d.p_yes(), 3)
            if v["checks"]:
                v["match"] = round(sum(v["checks"].values()) / len(v["checks"]), 3)

    engine = "rules"
    recipes: Optional[List[Dict[str, Any]]] = None
    if ready:
        say(0.03, "the AI model is designing three looks")
        recipes = ask(description, caption.get("text", ""), frame, language, rtl)
    if recipes:
        engine = "ai"
    else:
        recipes = recipes_from_intent(intent)
    variants = build(recipes, (0.15, 0.55))
    judge(variants, (0.55, 0.7))

    if engine == "ai" and max((v["match"] or 0.0 for v in variants), default=0.0) < 0.4:
        say(0.72, "none fit well, designing again")
        again = ask(description, caption.get("text", ""), frame, language, rtl,
                    "The previous looks did not match the description. Follow it more literally: use the colours and effects it names.")
        if again:
            extra = build(again, (0.74, 0.88))
            judge(extra, (0.88, 0.96))
            variants = variants + extra

    for v in variants:
        v["score"] = round(_score(v), 3)
    variants = sorted(variants, key=lambda v: v["score"], reverse=True)[:3]
    say(1.0, "done")
    return {"variants": variants, "engine": engine, "backdrop": round(backdrop, 3), "moment": round(when, 2), "asked": [k for k, _ in asked]}


def _score(v: Dict[str, Any]) -> float:
    """Readability (how close the weaker word is to a comfortable 4.5:1) and, when judged, how well it fits the words."""
    read = min(1.0, min(v["readability"]["waiting"], v["readability"]["spoken"]) / 4.5)
    return read if v["match"] is None else 0.4 * read + 0.6 * v["match"]


# ─────────────────────────────────────────────────────────────
# Saved looks
# ─────────────────────────────────────────────────────────────
_store_lock = threading.Lock()


class Store:
    """The person's saved looks: one small JSON file, newest first."""

    def __init__(self, path: Path):
        self.path = path

    def _read(self) -> List[Dict[str, Any]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, ValueError):
            return []

    def all(self) -> List[Dict[str, Any]]:
        return self._read()

    def add(self, name: str, look: Dict[str, Any]) -> Dict[str, Any]:
        entry = {"id": "look_" + uuid.uuid4().hex[:8], "name": " ".join(str(name).split())[:40] or "My look", "look": clean(look), "created": round(time.time())}
        with _store_lock:
            items = [entry] + self._read()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(items[:60], ensure_ascii=False, indent=1), encoding="utf-8")
        return entry

    def remove(self, look_id: str) -> bool:
        with _store_lock:
            items = self._read()
            kept = [x for x in items if x.get("id") != look_id]
            if len(kept) == len(items):
                return False
            self.path.write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")
        return True
