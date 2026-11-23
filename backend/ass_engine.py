#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ass_engine.py — High-precision Advanced Substation Alpha (.ass) generator.
Translates user captions, words, and 180+ visual presets into pixel-perfect ASS events.
Features:
- RTL HarfBuzz cursive Persian glyph advance calibration
- Exact 0.0px centered vector drawing boxes (\\p1 ... \\p0)
- Multi-animation engine: Shifting Box, Bouncy Pop, Karaoke, Hormozi, MrBeast, Neon, etc.
- Synchronized emoji badges above keywords
- High-speed NVENC video burning via FFmpeg libass
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Every subtitle is drawn this much bigger than the size in its style, so the text reads easily on a phone. The browser preview
# (frontend/src/components/Player/VideoPlayer.tsx, SUBTITLE_SIZE_BOOST) uses the same number, so both show the same size.
SUBTITLE_SIZE_BOOST = 1.4

# Calibrated HarfBuzz / Vazirmatn cursive Persian glyph width factors (relative to font_size)
_PERSIAN_GLYPH_WIDTHS: Dict[str, float] = {
    # Narrow letters
    "ا": 0.22, "آ": 0.24, "ل": 0.26, "د": 0.30, "ذ": 0.30, "ر": 0.22, "ز": 0.22,
    "ژ": 0.22, "و": 0.28, "،": 0.18, "؛": 0.18, ":": 0.18, ".": 0.16, " ": 0.25,
    # Standard letters
    "ب": 0.40, "پ": 0.40, "ت": 0.40, "ث": 0.40, "ن": 0.36, "ی": 0.38, "ئ": 0.36,
    "ک": 0.40, "گ": 0.42, "ف": 0.38, "ق": 0.42, "ه": 0.32,
    # Wide letters
    "س": 0.52, "ش": 0.54, "ص": 0.52, "ض": 0.52, "ط": 0.48, "ظ": 0.48,
    "ع": 0.40, "غ": 0.42, "ح": 0.40, "خ": 0.40, "ج": 0.40, "چ": 0.40, "م": 0.42,
    # Persian digits (U+06F0..U+06F9) — same advance as ASCII digits (0.45)
    "۰": 0.45, "۱": 0.45, "۲": 0.45, "۳": 0.45, "۴": 0.45,
    "۵": 0.45, "۶": 0.45, "۷": 0.45, "۸": 0.45, "۹": 0.45,
}

# The glyph table above is measured on Vazirmatn. A different face for highlighted words (Lalezar by
# default) sets wider, so those words are measured this much wider or their box overlaps the neighbours.
_DISPLAY_FACE_WIDER = 1.14

# Zero-width formatting marks occupy no advance width
_ZERO_WIDTH_CHARS = frozenset("\u200c\u200d\u200e\u200f\ufeff")

_RTL_CHARS_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")

def _has_h264_nvenc() -> bool:
    """True when the NVIDIA H.264 encoder really works here (hwenc.py tests it once per process)."""
    import hwenc

    return hwenc.has("h264_nvenc")


def is_rtl(text: str) -> bool:
    """Return True if text contains Arabic/Persian characters."""
    return bool(_RTL_CHARS_RE.search(text))


def hex_to_ass_bgr(hex_str: str) -> str:
    """Convert #RRGGBB hex color to ASS &HBBGGRR& format."""
    c = hex_str.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        return "&HFFFFFF&"
    r, g, b = c[0:2], c[2:4], c[4:6]
    return f"&H{b.upper()}{g.upper()}{r.upper()}&"


def format_ass_time(sec: float) -> str:
    """Convert float seconds to ASS timestamp H:MM:SS.cc"""
    if sec < 0:
        sec = 0.0
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - math.floor(sec)) * 100))
    if cs >= 100:
        cs = 0
        s += 1
        if s >= 60:
            s = 0
            m += 1
            if m >= 60:
                m = 0
                h += 1
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def make_box_path(w: float, h: float, r: float = 8.0) -> str:
    """
    Generate ASS vector drawing path (0..w, 0..h).
    Libass \\an5 centers the bounding box exactly at \\pos(x, y).
    """
    if r <= 0.5:
        return f"m 0 0 l {w:.1f} 0 l {w:.1f} {h:.1f} l 0 {h:.1f}"
    r = min(r, w * 0.45, h * 0.45)
    k = 0.5522847498 * r
    return (
        f"m {r:.1f} 0 "
        f"l {w - r:.1f} 0 "
        f"b {w - r + k:.1f} 0 {w:.1f} {r - k:.1f} {w:.1f} {r:.1f} "
        f"l {w:.1f} {h - r:.1f} "
        f"b {w:.1f} {h - r + k:.1f} {w - r + k:.1f} {h:.1f} {w - r:.1f} {h:.1f} "
        f"l {r:.1f} {h:.1f} "
        f"b {r - k:.1f} {h:.1f} 0 {h - r + k:.1f} 0 {h - r:.1f} "
        f"l 0 {r:.1f} "
        f"b 0 {r - k:.1f} {r - k:.1f} 0 {r:.1f} 0"
    )


def estimate_word_width(word: str, font_size: float) -> float:
    """Measure cursive HarfBuzz advance width for Persian/English."""
    total = 0.0
    for ch in word:
        if ch in _ZERO_WIDTH_CHARS:
            # ZWNJ/ZWJ/ bidi marks / BOM have zero advance
            continue
        if ch in _PERSIAN_GLYPH_WIDTHS:
            total += _PERSIAN_GLYPH_WIDTHS[ch] * font_size
        elif ord(ch) < 128:
            # ASCII / Latin
            total += 0.45 * font_size
        else:
            total += 0.40 * font_size
    return max(total, font_size * 0.4)


# ─────────────────────────────────────────────────────────────
# Real word widths, measured with the renderer itself
# ─────────────────────────────────────────────────────────────
# Every word is its own ASS event placed by this file, so the gaps between words are only as good as the widths the layout
# believes. The table above is a guess per letter: it does not know that Persian letters change shape when they join, nor
# how wide another font draws them, and words ended up touching ("روزهاآب") or drifting apart. `measure_words` asks libass,
# the program that draws the export, how wide each word really comes out, and remembers the answer.
_MEASURE_SIZE = 100.0               # font size the words are measured at; widths scale in proportion to the size
_ROW_H, _ROWS, _SHEET_W = 220, 30, 3000
_FONTS_DIR = Path(__file__).resolve().parent.parent / "fonts"
_WIDTHS_FILE = Path(__file__).resolve().parent.parent / "cache" / "word_widths.json"
_widths: Dict[str, List[float]] = {}
_widths_loaded = False


def _fonts_stamp() -> str:
    """Changes when a font file is added, replaced or removed: measurements made with other fonts are then not used."""
    try:
        return "|".join(f"{f.name}:{f.stat().st_size}" for f in sorted(_FONTS_DIR.glob("*.[to]tf")))
    except OSError:
        return ""


def _load_widths() -> None:
    global _widths_loaded
    if _widths_loaded:
        return
    _widths_loaded = True
    try:
        import json

        data = json.loads(_WIDTHS_FILE.read_text(encoding="utf-8"))
        if data.get("fonts") == _fonts_stamp():
            _widths.update(data.get("widths") or {})
    except (OSError, ValueError):
        pass


def _save_widths() -> None:
    try:
        import json

        _WIDTHS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = _WIDTHS_FILE.with_name(_WIDTHS_FILE.name + ".tmp")
        tmp.write_text(json.dumps({"fonts": _fonts_stamp(), "widths": _widths}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, _WIDTHS_FILE)
    except OSError:
        pass


def _width_key(text: str, font: str, bold: int) -> str:
    return f"{font}|{1 if bold else 0}|{text}"


def measure_words(items: List[Tuple[str, str, int]]) -> None:
    """Measure every (text, font name, bold flag) not measured before and remember it.

    All the missing words are drawn by libass in one ffmpeg run: white on black, one word per row of a tall sheet, each centred
    on the middle of its row with the same `\\an5\\pos` the subtitles use. For each row the lit columns give the word's real
    width and how far its ink sits from the point it was centred on (libass centres the advance box, and a word's ink is
    rarely symmetric inside it). Stored per word as [width, offset] at `_MEASURE_SIZE`. A word that could not be measured is
    simply left out and `word_metrics` falls back to the letter table.
    """
    import numpy as np

    _load_widths()
    todo = [it for it in dict.fromkeys(items) if it[0].strip() and _width_key(*it) not in _widths]
    if not todo:
        return
    sheets = [todo[k:k + _ROWS] for k in range(0, len(todo), _ROWS)]
    height = _ROW_H * _ROWS
    try:
        with tempfile.TemporaryDirectory() as tmp:
            ass = Path(tmp) / "measure.ass"
            rows = [
                "[Script Info]", "ScriptType: v4.00+", "WrapStyle: 2", f"PlayResX: {_SHEET_W}", f"PlayResY: {height}", "ScaledBorderAndShadow: yes", "",
                "[V4+ Styles]",
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
                f"Style: M,Vazirmatn,{_MEASURE_SIZE:.0f},&H00FFFFFF&,&H00000000&,&H00000000&,&H00000000&,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1", "",
                "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
            ]
            for n, sheet in enumerate(sheets):
                for r, (text, font, bold) in enumerate(sheet):
                    rows.append(f"Dialogue: 0,{format_ass_time(n)},{format_ass_time(n + 1)},M,,0,0,0,,"
                                f"{{\\an5\\pos({_SHEET_W / 2:.0f},{r * _ROW_H + _ROW_H / 2:.0f})\\fn{font}\\b{1 if bold else 0}\\bord0\\shad0}}{text}")
            ass.write_text("\n".join(rows) + "\n", encoding="utf-8")
            esc = lambda q: str(q).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")  # noqa: E731
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=black:s={_SHEET_W}x{height}:r=1:d={len(sheets)}",
                 "-vf", f"ass=filename='{esc(ass)}':fontsdir='{esc(_FONTS_DIR)}',format=gray", "-frames:v", str(len(sheets)), "-f", "rawvideo", "-"],
                capture_output=True, timeout=120)
        raw = np.frombuffer(proc.stdout, dtype=np.uint8)
        if proc.returncode != 0 or raw.size != len(sheets) * height * _SHEET_W:
            return
        frames = raw.reshape(len(sheets), height, _SHEET_W)
        for n, sheet in enumerate(sheets):
            for r, it in enumerate(sheet):
                cols = np.flatnonzero((frames[n, r * _ROW_H:(r + 1) * _ROW_H] > 60).any(axis=0))
                if cols.size and cols[0] > 0 and cols[-1] < _SHEET_W - 1:       # ink touching the sheet's edge was cut: not a measurement
                    left, right = float(cols[0]), float(cols[-1] + 1)
                    _widths[_width_key(*it)] = [round(right - left, 1), round((left + right) / 2.0 - _SHEET_W / 2.0, 1)]
        _save_widths()
    except (OSError, subprocess.SubprocessError, ValueError):
        return


def word_metrics(text: str, font: str, bold: int, font_size: float, wider: float = 1.0) -> Tuple[float, float]:
    """(width, offset) of a word in pixels at `font_size`: how wide its ink is, and how far the middle of the ink sits to the right
    of the point libass centres the word on. Measured when `measure_words` has seen the word; otherwise the letter table's guess
    (times `wider` for a display face) and no offset."""
    got = _widths.get(_width_key(text, font, bold))
    if got:
        k = font_size / _MEASURE_SIZE
        return max(got[0] * k, font_size * 0.2), got[1] * k
    return estimate_word_width(text, font_size) * wider, 0.0


def bidi_word(text: str, rtl: bool) -> str:
    """A word of a right-to-left caption, wrapped in right-to-left marks (U+200F, drawn as nothing).

    Each word is its own ASS event, and libass lays an event out left to right unless told otherwise. Persian letters still run
    right to left inside it, but a comma, full stop or question mark has no direction of its own and takes the event's: «هست،»
    came out with its comma on the right, before the word. A mark on each side puts the punctuation between two right-to-left
    characters, so it stays where the writer put it: after the word, on its left."""
    return f"\u200f{text}\u200f" if rtl and text else text


def transform_word_text(text: str, mode: str) -> str:
    """Apply preset text_transform to the emitted word text."""
    if mode == "uppercase":
        return text.upper()
    if mode == "capitalize":
        return text[:1].upper() + text[1:]
    return text


def weight_to_bold_flag(weight: Any) -> int:
    """Map preset font_weight names to the ASS Bold field (-1 = bold, 0 = regular)."""
    w = str(weight or "Bold").strip().lower()
    return 0 if w in ("regular", "book", "light", "thin", "medium") else -1


def _active_anim_tags(
    anim_type: str,
    pop_scale: float,
    pop_dur: float,
    slice_ms: int,
    word_w: float,
    word_y: float,
    font_sz: float,
    pos_x: float,
    rtl: bool,
    glow_c: Optional[str],
) -> str:
    """Compose animation override tags for the active word per animation_type."""
    pk = max(1, int(pop_dur * 500))
    pk2 = max(2, int(pop_dur * 1000))
    pop_pct = int(pop_scale * 100)
    settle = max(1, int(min(0.4, slice_ms / 1000.0) * 1000))
    glow = f"\\blur2.5\\3c{glow_c}\\4c{glow_c}" if glow_c else ""

    if anim_type == "karaoke_fill":
        # Karaoke \k fill timing is appended by the caller
        return glow

    if anim_type == "typewriter":
        # Per-character style reveal: growing \clip over the word
        half_h = font_sz * 0.85
        x0 = pos_x - word_w / 2.0
        x1 = pos_x + word_w / 2.0
        ytop = word_y - half_h
        ybot = word_y + half_h
        rev = max(1, slice_ms - 20)
        if rtl:
            return (
                f"\\clip({x1:.0f},{ytop:.0f},{x1:.0f},{ybot:.0f})"
                f"\\t(0,{rev},\\clip({x0:.0f},{ytop:.0f},{x1:.0f},{ybot:.0f})){glow}"
            )
        return (
            f"\\clip({x0:.0f},{ytop:.0f},{x0:.0f},{ybot:.0f})"
            f"\\t(0,{rev},\\clip({x0:.0f},{ytop:.0f},{x1:.0f},{ybot:.0f})){glow}"
        )

    if anim_type == "underline":
        # Tracer bar is emitted separately (Layer 0); the word just holds steady
        return f"\\fscx100\\fscy100{glow}"

    if anim_type == "hormozi_flash":
        # Word-snap scale pop
        return f"\\fscx120\\fscy120\\t(0,{pk2},\\fscx100\\fscy100){glow}"

    if anim_type == "mrbeast":
        # Explosive snap pop with a tilt settle
        return f"\\fscx130\\fscy130\\frz-3\\t(0,{pk2},\\fscx100\\fscy100\\frz0){glow}"

    if anim_type == "neon_glow":
        # Pulsing neon halo
        half = max(1, slice_ms // 2)
        end = max(half + 1, slice_ms)
        g = f"\\3c{glow_c}\\4c{glow_c}" if glow_c else ""
        return f"\\blur2{g}\\t(0,{half},\\blur5)\\t({half},{end},\\blur2)"

    if anim_type == "glow_wave":
        # Soft radial wave sweeping inward across the phrase
        rev = max(1, slice_ms - 20)
        g = f"\\3c{glow_c}\\4c{glow_c}" if glow_c else ""
        return f"\\blur6{g}\\t(0,{rev},\\blur1.5)"

    if anim_type == "tilt_3d":
        # 3D kinetic tilt-in
        return f"\\frx35\\fry-25\\t(0,{settle},\\frx0\\fry0){glow}"

    if anim_type == "bouncy_pop":
        # Overshoot bounce: 80% -> peak -> 95% -> 100%
        mid = max(pk + 1, int(pop_dur * 900))
        end = max(mid + 1, int(pop_dur * 1400))
        return (
            f"\\fscx80\\fscy80"
            f"\\t(0,{pk},\\fscx{pop_pct}\\fscy{pop_pct})"
            f"\\t({pk},{mid},\\fscx95\\fscy95)"
            f"\\t({mid},{end},\\fscx100\\fscy100){glow}"
        )

    if anim_type == "cinematic":
        # Slow dramatic fade-up
        slow = max(1, int(min(0.6, slice_ms / 1000.0) * 1000))
        return f"\\fad(120,0)\\fscx96\\fscy96\\t(0,{slow},\\fscx100\\fscy100){glow}"

    if anim_type == "ali_abdaal":
        # Calm glass pill — gentle ease, no pop
        return f"\\fad(80,0)\\fscx98\\fscy98\\t(0,{settle},\\fscx100\\fscy100){glow}"

    if anim_type == "pastel":
        # Soft cozy badge ease
        return f"\\fad(60,0)\\fscx96\\fscy96\\t(0,{settle},1.6,\\fscx100\\fscy100){glow}"

    if anim_type == "comic":
        # Cartoon snap with a straightening tilt
        return f"\\fscx115\\fscy115\\frz-4\\t(0,{pk2},\\fscx100\\fscy100\\frz0){glow}"

    if anim_type == "single_word":
        # RSVP rapid flash
        return (
            f"\\fscx130\\fscy130\\alpha&H40&"
            f"\\t(0,70,\\alpha&H00&)"
            f"\\t(0,{pk2},\\fscx100\\fscy100)"
            f"\\fad(0,70){glow}"
        )

    # shifting_box and unknown types → default ramp pop (85% -> peak -> 100%)
    return (
        f"\\fscx85\\fscy85"
        f"\\t(0,{pk},\\fscx{pop_pct}\\fscy{pop_pct})"
        f"\\t({pk},{pk2},\\fscx100\\fscy100){glow}"
    )


class _Look:
    """Everything the event loop reads from one preset, already scaled to the video size.

    A caption may carry its own `look` (a few preset fields that replace the global preset for that
    caption only), so the loop builds one `_Look` for the base preset and one more for every caption
    that overrides something. Nothing here touches the file: it only turns preset fields into numbers,
    ASS colours and tags.
    """

    def __init__(self, preset: Dict[str, Any], scale: float, video_h: int, own: bool = False):
        self.font_name = preset.get("font_family", "Vazirmatn")
        self.font_size = float(preset.get("font_size", 58.0)) * SUBTITLE_SIZE_BOOST * scale
        self.imp_font_name = preset.get("important_font_family") or "Lalezar"
        self.imp_font_size = float(preset.get("important_font_size", 62.0)) * SUBTITLE_SIZE_BOOST * scale
        self.primary_c = hex_to_ass_bgr(preset.get("primary_color", "#FFFFFF"))
        self.active_c = hex_to_ass_bgr(preset.get("active_color", "#FFE600"))
        self.imp_c = hex_to_ass_bgr(preset.get("important_color", "#FF3355"))
        self.outline_c = hex_to_ass_bgr(preset.get("outline_color", "#000000"))
        self.shadow_c = hex_to_ass_bgr(preset.get("shadow_color", "#000000"))
        self.outline_w = float(preset.get("outline_width", 4.0)) * scale
        self.shadow_s = float(preset.get("shadow_size", 4.0)) * scale

        self.box_enabled = bool(preset.get("box_enabled", True))
        self.box_c = hex_to_ass_bgr(preset.get("box_color", "#FFE600"))
        self.box_txt_c = hex_to_ass_bgr(preset.get("box_active_text_color", "#000000"))
        self.box_imp_c = hex_to_ass_bgr(preset.get("box_important_color", "#FF3355"))
        self.box_pad_x = float(preset.get("box_padding_x", 20.0)) * scale
        self.box_pad_y = float(preset.get("box_padding_y", 12.0)) * scale
        self.box_radius = float(preset.get("box_corner_radius", 8.0)) * scale
        self.box_alpha_tag = _alpha_tag(float(preset.get("box_opacity", 1.0)))

        self.anim_type = str(preset.get("animation_type", "shifting_box") or "shifting_box")
        self.pop_scale = float(preset.get("pop_scale", 1.14))
        self.pop_dur = float(preset.get("pop_duration", 0.13))
        self.emoji_on = bool(preset.get("emoji_enabled", True))
        self.text_transform = str(preset.get("text_transform", "none") or "none").lower()
        self.font_bold = weight_to_bold_flag(preset.get("font_weight", "Bold"))
        self.imp_bold = weight_to_bold_flag(preset.get("important_font_weight", "Black"))
        self.glow_c = hex_to_ass_bgr(preset["glow_color"]) if preset.get("glow_color") else None
        self.h_align = str(preset.get("horizontal_align", "center") or "center").lower()
        self.word_spacing = float(preset.get("word_spacing", 18.0)) * scale
        self.max_words_per_line = max(1, int(preset.get("max_words_per_line", 4) or 4))
        self.line_spacing = max(0.5, float(preset.get("line_spacing", 1.30)))
        self.target_y = video_h * (1.0 - float(preset.get("position_from_bottom_pct", 13.0)) / 100.0)

        # Extras a caption's own look can switch on: a plate behind the whole phrase, a bar under it
        # and a halo around every word.
        self.plate = bool(preset.get("plate_enabled", False))
        self.plate_c = hex_to_ass_bgr(preset.get("plate_color", "#000000"))
        self.plate_alpha_tag = _alpha_tag(float(preset.get("plate_opacity", 0.6)))
        self.plate_radius = float(preset.get("plate_radius", 24.0)) * scale
        self.plate_pad_x = float(preset.get("plate_padding_x", 36.0)) * scale
        self.plate_pad_y = float(preset.get("plate_padding_y", 20.0)) * scale
        self.plate_border_c = hex_to_ass_bgr(preset.get("plate_border_color", "#FFFFFF"))
        self.plate_border_w = float(preset.get("plate_border_width", 0.0)) * scale
        self.accent = bool(preset.get("accent_enabled", False))
        self.accent_c = hex_to_ass_bgr(preset.get("accent_color", "#FFE600"))
        self.accent_h = float(preset.get("accent_height", 8.0)) * scale
        self.halo = float(preset.get("glow_strength", 0.0)) * scale
        # The older glow blurs the spoken word's own outline. A caption look draws its glow as a halo
        # instead, so only the two glow animations (which are built on it) keep the blur.
        self.anim_glow = self.glow_c if not own or self.anim_type in ("neon_glow", "glow_wave") else None


def _alpha_tag(opacity: float) -> str:
    """The `\\1a` override for an opacity in 0..1, or nothing when fully opaque (so old output stays identical)."""
    opacity = min(max(opacity, 0.0), 1.0)
    return "" if opacity >= 0.999 else f"\\1a&H{int(round((1.0 - opacity) * 255)):02X}&"


class AssEngine:
    """Generates complete ASS subtitles with animated vector boxes and pops."""

    def __init__(self, video_w: int = 1080, video_h: int = 1920, fps: float = 30.0):
        self.video_w = video_w
        self.video_h = video_h
        self.fps = fps
        # Scale reference to 1080x1920 canvas
        self.scale_factor = video_w / 1080.0

    def generate(
        self,
        captions: List[Dict[str, Any]],
        preset: Dict[str, Any],
        output_path: str | Path
    ) -> Path:
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        base = _Look(preset, self.scale_factor, self.video_h)

        # Header
        header = f"""[Script Info]
Title: Video-Editor Studio Subtitles
ScriptType: v4.00+
WrapStyle: 2
PlayResX: {self.video_w}
PlayResY: {self.video_h}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{base.font_name},{base.font_size:.1f},{base.primary_c},&H00000000&,{base.outline_c},{base.shadow_c},{base.font_bold},0,0,0,100,100,0,0,1,{base.outline_w:.1f},{base.shadow_s:.1f},5,40,40,40,1
Style: Important,{base.imp_font_name},{base.imp_font_size:.1f},{base.imp_c},&H00000000&,{base.outline_c},{base.shadow_c},{base.imp_bold},0,0,0,100,100,0,0,1,{base.outline_w:.1f},{base.shadow_s:.1f},5,40,40,40,1
Style: BoxDrawing,{base.font_name},{base.font_size:.1f},{base.box_c},&H00000000&,&H00000000&,&H00000000&,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: EmojiStyle,Noto Color Emoji,{base.font_size*0.9:.1f},&H00FFFFFF&,&H00000000&,&H00000000&,&H00000000&,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

        events: List[str] = []

        for cap in captions:
            words = cap.get("words", [])
            if not words:
                continue

            # A caption's own look replaces the global preset for this caption only.
            own = cap.get("look") if isinstance(cap.get("look"), dict) and cap.get("look") else None
            L = _Look({**preset, **own}, self.scale_factor, self.video_h, own=True) if own else base
            font_size, imp_font_size, imp_font_name, font_name = L.font_size, L.imp_font_size, L.imp_font_name, L.font_name
            outline_w, shadow_s, target_y = L.outline_w, L.shadow_s, L.target_y

            cap_start = float(cap["start"])
            cap_end = float(cap["end"])
            rtl = is_rtl(cap.get("text", ""))

            # Apply text_transform up-front so measurement matches the output
            texts = [bidi_word(transform_word_text(w.get("text", ""), L.text_transform), rtl) for w in words]
            faces = [(imp_font_name, L.imp_bold) if w.get("is_important") else (font_name, L.font_bold) for w in words]
            measure_words([(t, f, b) for t, (f, b) in zip(texts, faces)])

            # Important words are drawn in a wider display face, so their box
            # has to be measured at that size or the highlight clips the glyphs.
            def metrics(fit: float) -> List[Tuple[float, float]]:
                return [word_metrics(t, f, b, (imp_font_size if w.get("is_important") else font_size) * fit,
                                     _DISPLAY_FACE_WIDER if w.get("is_important") and imp_font_name != font_name else 1.0)
                        for t, (f, b), w in zip(texts, faces, words)]

            measured = metrics(1.0)
            word_widths = [m[0] for m in measured]
            # The box behind the spoken word reaches `box_pad_x` past its ink on each side: the gap between words is kept a little
            # wider than that, or the box would lie on the neighbouring word's letters.
            spacing = max(L.word_spacing, L.box_pad_x + 8.0 * self.scale_factor) if L.box_enabled else L.word_spacing
            phrase_w = sum(word_widths) + max(0, len(words) - 1) * spacing

            # Fit: shrink the whole phrase (down to 55%) before wrapping lines
            max_phrase_w = self.video_w * 0.92
            fit_scale = 1.0
            if phrase_w > max_phrase_w:
                fit_scale = max(0.55, max_phrase_w / phrase_w)
            if fit_scale < 1.0:
                measured = metrics(fit_scale)
                word_widths = [m[0] for m in measured]
                spacing *= fit_scale
                phrase_w = sum(word_widths) + max(0, len(words) - 1) * spacing

            # Wrap into lines: respect max_words_per_line and the width budget
            lines_idx: List[List[int]] = []
            cur_line: List[int] = []
            cur_w = 0.0
            for i, w_width in enumerate(word_widths):
                add_w = w_width if not cur_line else w_width + spacing
                if cur_line and (len(cur_line) >= L.max_words_per_line or cur_w + add_w > max_phrase_w):
                    lines_idx.append(cur_line)
                    cur_line = []
                    cur_w = 0.0
                    add_w = w_width
                cur_line.append(i)
                cur_w += add_w
            if cur_line:
                lines_idx.append(cur_line)

            # Words are placed by the middle of their ink; libass centres the advance box, so each text event is drawn this far
            # to the side for the ink to land where the layout put it (the box and the emoji sit on the ink's middle as they are).
            ink_off = [m[1] for m in measured]
            line_gap = font_size * fit_scale * L.line_spacing
            n_lines = len(lines_idx)
            # Low subtitles must not run off the bottom: a block of several lines is lifted until its last line ends 4% above the edge.
            target_y = min(target_y, self.video_h * 0.96 - (n_lines - 1) / 2.0 * line_gap - font_size * fit_scale * 0.6)
            margin_x = self.video_w * 0.05
            word_positions: List[Tuple[float, float, float]] = [
                (0.0, 0.0, target_y) for _ in words
            ]

            for line_no, line_idx in enumerate(lines_idx):
                line_w = sum(word_widths[i] for i in line_idx) + max(0, len(line_idx) - 1) * spacing
                # horizontal_align shifts the line's start edge
                if L.h_align == "left":
                    start_x = margin_x
                elif L.h_align == "right":
                    start_x = self.video_w - margin_x - line_w
                else:
                    start_x = (self.video_w - line_w) / 2.0
                word_y = target_y + (line_no - (n_lines - 1) / 2.0) * line_gap

                if rtl:
                    # Right to left layout
                    curr_right = start_x + line_w
                    for i in line_idx:
                        w_width = word_widths[i]
                        word_positions[i] = (curr_right - w_width / 2.0, w_width, word_y)
                        curr_right -= (w_width + spacing)
                else:
                    # Left to right layout
                    curr_left = start_x
                    for i in line_idx:
                        w_width = word_widths[i]
                        word_positions[i] = (curr_left + w_width / 2.0, w_width, word_y)
                        curr_left += (w_width + spacing)

            # Decoration behind the whole phrase (plate, bar). It lasts as long as the caption.
            if L.plate or L.accent:
                events += self._decoration(L, cap_start, cap_end, word_positions, texts, words, fit_scale)

            # Emit events for each word duration
            for active_idx, active_w in enumerate(words):
                w_start = float(active_w["start"])
                # Extend active word time to next word start to avoid flicker gap
                if active_idx + 1 < len(words):
                    w_end = float(words[active_idx + 1]["start"])
                else:
                    w_end = cap_end

                t_start_s = format_ass_time(w_start)
                t_end_s = format_ass_time(w_end)
                slice_ms = int(max(0.05, w_end - w_start) * 1000)

                # 0. Halo behind every word (Layer 0, under the box and the text)
                if L.halo > 0 and L.glow_c:
                    for w_idx, w in enumerate(words):
                        hx, _hw, hy = word_positions[w_idx]
                        hot = w.get("is_important", False)
                        h_font = f"\\fn{imp_font_name}\\fs{imp_font_size:.1f}" if hot else f"\\fn{font_name}\\fs{font_size:.1f}"
                        events.append(
                            f"Dialogue: 0,{t_start_s},{t_end_s},Default,,0,0,0,,"
                            f"{{\\an5\\pos({hx - ink_off[w_idx]:.1f},{hy:.1f}){h_font}\\1c{L.glow_c}\\3c{L.glow_c}\\bord{outline_w + L.halo:.1f}\\blur{L.halo * 0.8:.1f}\\shad0}}{texts[w_idx]}"
                        )

                # 1. Background Box (Layer 0)
                if L.box_enabled:
                    pos_x, width, word_y = word_positions[active_idx]
                    # Box tracks the *rendered* text: use this word's display
                    # font (important words are larger) and the same fit_scale
                    # that shrank the phrase, so the pill never clips tall
                    # glyphs or float oversized around shrunk text.
                    eff_font = (imp_font_size if active_w.get("is_important") else font_size) * fit_scale
                    eff_pad_x = L.box_pad_x * fit_scale
                    eff_pad_y = L.box_pad_y * fit_scale
                    box_w = width + eff_pad_x * 2
                    box_h = eff_font * 1.35 + eff_pad_y * 2
                    b_path = make_box_path(box_w, box_h, L.box_radius * fit_scale)
                    b_color = L.box_imp_c if active_w.get("is_important") else L.box_c

                    events.append(
                        f"Dialogue: 0,{t_start_s},{t_end_s},BoxDrawing,,0,0,0,,"
                        f"{{\\an5\\pos({pos_x:.1f},{word_y:.1f})\\1c{b_color}{L.box_alpha_tag}\\bord0\\shad0\\p1}}{b_path}{{\\p0}}"
                    )

                # 2. Text of all words during this active slice (Layer 1)
                for w_idx, w in enumerate(words):
                    pos_x, width, word_y = word_positions[w_idx]
                    is_active = (w_idx == active_idx)
                    is_imp = w.get("is_important", False)
                    custom_c = w.get("custom_color")

                    style_name = "Important" if is_imp else "Default"
                    font_tag = f"\\fn{imp_font_name}\\fs{imp_font_size:.1f}" if is_imp else ""
                    if own:
                        # The header styles hold the global look, so a caption with its own look spells its font out.
                        face, size, bold = (imp_font_name, imp_font_size, L.imp_bold) if is_imp else (font_name, font_size, L.font_bold)
                        font_tag = f"\\fn{face}\\fs{size:.1f}\\b{1 if bold else 0}"
                    word_text = texts[w_idx] if w_idx < len(texts) else str(w.get("text", ""))
                    if is_active:
                        # Active Spoken Word
                        color = hex_to_ass_bgr(custom_c) if custom_c else (L.box_txt_c if L.box_enabled else L.active_c)
                        bord_tag = "\\bord0\\shad0" if L.box_enabled else f"\\bord{outline_w:.1f}\\3c{L.outline_c}\\shad{shadow_s:.1f}"

                        anim_tags = _active_anim_tags(
                            anim_type=L.anim_type,
                            pop_scale=L.pop_scale,
                            pop_dur=L.pop_dur,
                            slice_ms=slice_ms,
                            word_w=width,
                            word_y=word_y,
                            font_sz=(imp_font_size if is_imp else font_size) * fit_scale,
                            pos_x=pos_x,
                            rtl=rtl,
                            glow_c=L.anim_glow,
                        )

                        events.append(
                            f"Dialogue: 1,{t_start_s},{t_end_s},{style_name},,0,0,0,,"
                            f"{{\\an5\\pos({pos_x - ink_off[w_idx]:.1f},{word_y:.1f}){font_tag}\\1c{color}{bord_tag}{anim_tags}}}{word_text}"
                        )

                        # 3. Emoji Badge (Layer 2)
                        emoji_char = w.get("emoji")
                        if L.emoji_on and emoji_char:
                            emoji_y = word_y - (font_size * 0.9 + L.box_pad_y) * fit_scale
                            t_pop_peak = max(1, int(L.pop_dur * 500))
                            t_pop_end = max(2, int(L.pop_dur * 1000))
                            emoji_anim = (
                                f"\\fscx80\\fscy80"
                                f"\\t(0,{t_pop_peak},\\fscx120\\fscy120)"
                                f"\\t({t_pop_peak},{t_pop_end},\\fscx100\\fscy100)"
                            )
                            events.append(
                                f"Dialogue: 2,{t_start_s},{t_end_s},EmojiStyle,,0,0,0,,"
                                f"{{\\an5\\pos({pos_x:.1f},{emoji_y:.1f}){emoji_anim}}}{emoji_char}"
                            )

                    else:
                        # Inactive Word (White with subtle border)
                        color = L.imp_c if is_imp else L.primary_c
                        events.append(
                            f"Dialogue: 1,{t_start_s},{t_end_s},{style_name},,0,0,0,,"
                            f"{{\\an5\\pos({pos_x - ink_off[w_idx]:.1f},{word_y:.1f}){font_tag}\\1c{color}\\bord{outline_w:.1f}\\3c{L.outline_c}\\shad{shadow_s:.1f}}}{word_text}"
                        )

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(header)
            f.write("\n".join(events) + "\n")

        return output_path

    @staticmethod
    def _decoration(L: _Look, start: float, end: float, positions: List[Tuple[float, float, float]],
                    texts: List[str], words: List[Dict[str, Any]], fit: float) -> List[str]:
        """The plate behind the whole phrase and the bar under it, as two vector drawings that last the whole caption.

        The phrase's outline is taken from where the words were placed (left-most and right-most word
        edge, top and bottom of the first and last line), so the plate hugs the text however many lines
        it has. Padding shrinks with the phrase when the phrase was squeezed to fit the width.
        """
        left = min(x - w / 2.0 for x, w, _ in positions)
        right = max(x + w / 2.0 for x, w, _ in positions)
        biggest = max((L.imp_font_size if w.get("is_important") else L.font_size) for w in words) * fit
        top = min(y for _, _, y in positions) - biggest * 0.675
        bottom = max(y for _, _, y in positions) + biggest * 0.675
        t0, t1 = format_ass_time(start), format_ass_time(end)
        out: List[str] = []
        edge = bottom
        if L.plate:
            pw = right - left + 2 * L.plate_pad_x * fit
            ph = bottom - top + 2 * L.plate_pad_y * fit
            cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
            border = f"\\bord{L.plate_border_w:.1f}\\3c{L.plate_border_c}" if L.plate_border_w > 0 else "\\bord0"
            out.append(
                f"Dialogue: 0,{t0},{t1},BoxDrawing,,0,0,0,,"
                f"{{\\an5\\pos({cx:.1f},{cy:.1f})\\fad(90,70)\\1c{L.plate_c}{L.plate_alpha_tag}{border}\\shad0\\p1}}"
                f"{make_box_path(pw, ph, L.plate_radius * fit)}{{\\p0}}"
            )
            edge = cy + ph / 2.0 + L.plate_border_w
            left, right = cx - pw / 2.0, cx + pw / 2.0
        if L.accent:
            bar_h = max(2.0, L.accent_h)
            bar_w = (right - left) * 0.9
            bar_y = edge + bar_h * 2.0
            out.append(
                f"Dialogue: 0,{t0},{t1},BoxDrawing,,0,0,0,,"
                f"{{\\an5\\pos({(left + right) / 2.0:.1f},{bar_y:.1f})\\fad(90,70)\\1c{L.accent_c}\\bord0\\shad0\\p1}}"
                f"{make_box_path(bar_w, bar_h, bar_h / 2.0)}{{\\p0}}"
            )
        return out


def burn_subtitles_nvenc(
    video_in: str | Path,
    ass_path: str | Path,
    video_out: str | Path,
    fonts_dir: str | Path,
    total_duration: float = 0.0,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None
) -> Path:
    """Burn ASS subtitles into video using FFmpeg libass, encoding on the NVIDIA card when it works and with x264 otherwise."""
    video_in = Path(video_in).resolve()
    ass_path = Path(ass_path).resolve()
    video_out = Path(video_out).resolve()
    fonts_dir = Path(fonts_dir).resolve()
    video_out.parent.mkdir(parents=True, exist_ok=True)

    # Escape path for libass filter
    escaped_ass = (
        str(ass_path)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(",", "\\,")
    )
    escaped_fonts = (
        str(fonts_dir)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(",", "\\,")
    )

    vf_str = f"subtitles=filename='{escaped_ass}':fontsdir='{escaped_fonts}'"

    # H.264 by default so the burned file plays back in the app's own preview.
    if _has_h264_nvenc():
        video_args = [
            "-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr",
            "-cq", "19", "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1", "-pix_fmt", "yuv420p",
        ]
    else:
        video_args = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_in),
        "-vf", vf_str,
        *video_args,
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(video_out)
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        bufsize=1
    )

    from enhancer import FRAME_RE, PROGRESS_RE, _time_to_seconds

    stderr_buf = []
    try:
        while True:
            line = proc.stderr.readline() if proc.stderr else ""
            if not line:
                if proc.poll() is not None:
                    break
                continue
            stderr_buf.append(line)
            m = PROGRESS_RE.search(line)
            if m and progress_callback and total_duration > 0:
                cur_sec = _time_to_seconds(m.group("time"))
                pct = min(99.9, round((cur_sec / total_duration) * 100.0, 1))
                frame_match = FRAME_RE.search(line)
                progress_callback({
                    "stage": "burning",
                    "percent": pct,
                    "fps": float(frame_match.group(2)) if frame_match else 0.0,
                    "speed": m.group("speed"),
                    "time_sec": cur_sec,
                    "total_sec": total_duration
                })

        rc = proc.wait()
        if rc != 0:
            err_msg = "".join(stderr_buf[-20:])
            raise RuntimeError(f"FFmpeg burn failed (code {rc}):\n{err_msg}")
    finally:
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()

    if progress_callback:
        progress_callback({"stage": "burning", "percent": 100.0, "done": True})

    return video_out
