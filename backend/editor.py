#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
editor.py — Timeline edit export.

One ffmpeg run applies the whole edit. The video graph has two halves:

  SOURCE TIME (seconds of the original clip, what the timeline shows)
    stabilize → crop / rotate / flip → basic look → look preset → adjust
    → effects → filters for chosen time ranges → canvas (aspect + blurred/colour background)
    → picture / video / sticker layers → text titles (libass, Persian-safe)
    → cut out ranges → speed
  OUTPUT TIME (seconds of the exported file)
    → constant frame rate → freeze frames → cut transitions
    → reverse / boomerang → fade from/to black → output size → encoder

Audio follows the same split: the clip's own sound is cut, sped up, given
its voice/EQ FX, freeze gaps are filled with silence, and then every added
track (music, sound effects, voiceover, a video layer's sound) is placed at
the output moment that matches its source-time position, optionally ducked
under the voice, and mixed.

Everything the UI sends is in source seconds; `map_time()` is the single
function that turns a source second into an output second, so the audio
placement, transitions and the browser preview all agree.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import custom_fx
import hwenc
from media_geometry import display_size
from effects import (
    adjust_filters, audio_fx_chain, audio_tempo_factor, cut_transition_filters,
    look_filters, video_effect_filters, zoom_moment_filters,
)
from enhancer import FRAME_RE, PROGRESS_RE, _available_encoders, _time_to_seconds

FONTS_DIR = Path(__file__).resolve().parent.parent / "fonts"
SAMPLE_RATE = 48000
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

DEFAULT_CROP: Dict[str, float] = {"x": 0.0, "y": 0.0, "w": 100.0, "h": 100.0}
DEFAULT_LOOK: Dict[str, float] = {
    "brightness": 0.0, "contrast": 1.0, "saturation": 1.0,
    "blur": 0.0, "grayscale": 0.0, "vignette": 0.0,
}
CANVAS_RATIOS: Dict[str, float] = {
    "9:16": 9 / 16, "16:9": 16 / 9, "1:1": 1.0, "4:5": 4 / 5, "4:3": 4 / 3, "3:4": 3 / 4, "21:9": 21 / 9,
}
OUTPUT_FORMATS = {"mp4", "webm", "gif", "mp3", "wav"}
TITLE_FONTS = {"Lalezar", "Vazirmatn", "Anton", "Bebas Neue", "Montserrat"}
# libass reads \fs as the font's full cell height (usWinAscent + usWinDescent),
# while the browser preview's font-size is the em size. Multiplying by each
# font's cell/em ratio makes exported titles as big as they look in the preview.
FONT_CELL_RATIO = {"Lalezar": 1.567, "Vazirmatn": 1.709, "Anton": 1.733, "Bebas Neue": 1.3, "Montserrat": 1.562}


def _clamp(value: Any, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = lo
    if math.isnan(v):
        v = lo
    return max(lo, min(hi, v))


def _filter_path(path: Path | str) -> str:
    """Quote a path for use as an ffmpeg filtergraph option value.

    Inside single quotes the graph's ``:`` , ``,`` and ``[`` separators are
    taken literally, so spaces/colons in a path can't corrupt the graph. Any
    backslash or single quote in the path itself is escaped first.
    """
    text = str(path).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{text}'"


def _even(value: float) -> int:
    return max(2, int(value) & ~1)


def _hex(color: Any, fallback: str = "000000") -> str:
    text = str(color or "").lstrip("#")
    if len(text) != 6 or any(c not in "0123456789abcdefABCDEF" for c in text):
        text = fallback
    return text.upper()


def probe_media(path: Path) -> Dict[str, Any]:
    """Width, height, fps, duration and audio presence of a media file."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height,r_frame_rate:stream_side_data=rotation:stream_tags=rotate:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    info: Dict[str, Any] = {"width": 0, "height": 0, "fps": 30.0, "has_audio": False, "has_video": False,
                            "duration": float((data.get("format") or {}).get("duration") or 0.0)}
    for stream in data.get("streams", []):
        kind = stream.get("codec_type")
        if kind == "video" and not info["has_video"]:
            info["has_video"] = True
            info["width"], info["height"] = display_size(stream)
            try:
                num, den = str(stream.get("r_frame_rate") or "30/1").split("/")
                fps = float(num) / float(den)
                if 1.0 <= fps <= 240.0:
                    info["fps"] = fps
            except (ValueError, ZeroDivisionError):
                pass
        elif kind == "audio":
            info["has_audio"] = True
    return info


# A first picture frame later than this (seconds after the start of the file) counts as "the picture comes in late".
# A phone video's single-frame start (0.03 s) does not.
LEAD_MIN = 0.05
# A "late" picture beyond this is a broken timestamp (a stream cut out of a long broadcast, say), not a recording: no frame
# is held that long, and the input is seeked as usual.
LEAD_MAX = 30.0


def picture_lead(path: Path) -> float:
    """Seconds between the start of the file and its first picture frame (0 for most files, and when it cannot be read).

    Kept apart from `probe_media` so what `/api/media/info` answers does not change.
    """
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_time:format=start_time",
             "-of", "json", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout
        data = json.loads(out)
        file_start = float((data.get("format") or {}).get("start_time") or 0.0)
        streams = data.get("streams") or []
        picture_start = float(streams[0].get("start_time")) if streams and streams[0].get("start_time") not in (None, "N/A") else file_start
        return max(0.0, picture_start - file_start)
    except (subprocess.SubprocessError, ValueError, TypeError, OSError):
        return 0.0


class Opening(NamedTuple):
    """How to open an input so that it plays from `start` seconds of the file with nothing lost.

    `-ss` before `-i` finds its place through the picture track. When `start` lies before the first picture frame (a
    screen or camera recording whose picture comes in a second after its sound), ffmpeg moves the seek onto that frame and
    every bit of sound before it is dropped: the first second of the video silently disappears. For that case the input is
    read from its very beginning (`seek` is None) and the part before `start` is cut off in the filter graph (`skip`),
    while the empty picture before the first frame is filled by holding that frame (`pad`).

        opening(0.0, 1.0)  -> seek None, skip 0.0, pad 1.0    (sound plays over the held first frame)
        opening(0.4, 1.0)  -> seek None, skip 0.4, pad 0.6
        opening(2.3, 1.0)  -> seek 2.3,  skip 0.0, pad 0.0    (the seek lands inside the picture: safe)
        opening(0.0, 0.03) -> seek None, skip 0.0, pad 0.0    (nothing to fill, and no `-ss 0`)
    """

    seek: Optional[float]
    skip: float
    pad: float

    def read(self, length: float) -> float:
        """Seconds to read (`-t`) to get `length` seconds from the start point."""
        return self.skip + length

    def video_head(self) -> Optional[str]:
        """Picture filters to put first: back to zero, then the held first frame when the picture comes late."""
        return f"setpts=PTS-STARTPTS,tpad=start_mode=clone:start_duration={self.pad:.4f}" if self.pad > 0 else None

    def audio_head(self) -> Optional[str]:
        """Sound filters to put first: the part before the start point is cut off."""
        return f"atrim=start={self.skip:.4f},asetpts=PTS-STARTPTS" if self.skip > 0.0005 else None

    def input_args(self, length: float, digits: int = 3) -> List[str]:
        """The `-ss` (when it is safe) and `-t` options of the input."""
        args = ["-ss", f"{self.seek:.{digits}f}"] if self.seek is not None else []
        return args + ["-t", f"{self.read(length):.{digits}f}"]


def opening(start: float, lead: float) -> Opening:
    start = max(0.0, float(start))
    if LEAD_MIN <= lead <= LEAD_MAX and start < lead:
        return Opening(None, start, lead - start)
    return Opening(start if start > 0.0005 else None, 0.0, 0.0)


def _probe(video_path: Path) -> Tuple[int, int, bool]:
    """Return (width, height, has_audio) for the first video stream."""
    info = probe_media(video_path)
    return info["width"], info["height"], info["has_audio"]


# ─────────────────────────────────────────────────────────────
# Timing: source seconds → output seconds
# ─────────────────────────────────────────────────────────────
def _normalized_cuts(
    cuts: Any, trim_start: float, trim_end: float,
) -> Tuple[List[Tuple[float, float]], float]:
    """Merge cut ranges, clamp to the trim window, return trim-relative pairs."""
    prepared: List[Tuple[float, float]] = []
    for pair in cuts or []:
        try:
            a = float(pair[0])
            b = float(pair[1])
        except (TypeError, ValueError, IndexError):
            continue
        a, b = min(a, b), max(a, b)
        a = _clamp(a, trim_start, trim_end)
        b = _clamp(b, trim_start, trim_end)
        if b - a >= 0.03:
            prepared.append((a, b))
    prepared.sort()
    merged: List[Tuple[float, float]] = []
    for a, b in prepared:
        if merged and a <= merged[-1][1] + 0.03:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    relative = [(a - trim_start, b - trim_start) for a, b in merged]
    removed = sum(b - a for a, b in relative)
    return relative, removed


class Timing:
    """All timing facts of one edit, computed once.

    base  = trim + cuts + speed (what the source becomes before freezes)
    final = base + freeze holds, doubled for boomerang
    """

    def __init__(self, edit: Dict[str, Any], duration: float) -> None:
        duration = max(0.0, float(duration or 0.0))
        self.start = _clamp(edit.get("trim_start") or 0.0, 0.0, duration)
        end = _clamp(edit.get("trim_end") or 0.0, 0.0, duration if duration > 0 else 1e9)
        if end <= self.start:
            end = duration if duration > self.start else self.start + 1.0
        self.end = end
        self.length = max(0.1, end - self.start)
        self.speed = _clamp(edit.get("speed", 1.0), 0.25, 4.0)
        self.cuts, removed = _normalized_cuts(edit.get("cuts"), self.start, self.end)
        self.base = max(0.05, (self.length - removed) / self.speed)
        self.playback = str(edit.get("playback") or "normal")
        if self.playback not in ("normal", "reverse", "boomerang"):
            self.playback = "normal"

        freezes: List[Tuple[float, float]] = []
        for item in edit.get("freezes") or []:
            try:
                at = float(item.get("at"))
                hold = _clamp(item.get("duration", 1.0), 0.1, 10.0)
            except (TypeError, ValueError, AttributeError):
                continue
            if self.start <= at <= self.end:
                freezes.append((self._base_time(at), hold))
        # Output-time freeze points, clamped inside the clip, max 20.
        self.freezes = sorted(
            [(min(max(0.0, t), self.base - 0.05), d) for t, d in freezes if self.base > 0.1]
        )[:20]
        held = sum(d for _, d in self.freezes)
        forward = self.base + held
        self.final = forward * 2 if self.playback == "boomerang" else forward

    def _base_time(self, src: float) -> float:
        """Source second → output second before freeze holds."""
        rel = _clamp(src - self.start, 0.0, self.length)
        removed = 0.0
        for a, b in self.cuts:
            if rel >= b:
                removed += b - a
            elif rel > a:
                removed += rel - a
        return max(0.0, (rel - removed) / self.speed)

    def map_time(self, src: float) -> float:
        """Source second → output second (forward pass, freezes included)."""
        t = self._base_time(src)
        return t + sum(d for at, d in self.freezes if at < t - 1e-6)

    def junctions(self) -> List[float]:
        """Output seconds where two kept pieces meet (one per cut range)."""
        points: List[float] = []
        for a, _b in self.cuts:
            if 0.02 < a < self.length - 0.02:
                t = self._base_time(self.start + a)
                points.append(t + sum(d for at, d in self.freezes if at < t - 1e-6))
        return points


def estimate_output_duration(edit: Dict[str, Any], duration: float) -> float:
    return Timing(edit, duration).final


def _atempo_chain(speed: float) -> List[str]:
    """atempo takes 0.5..100 per stage, so slow motion is chained."""
    parts: List[str] = []
    remaining = speed
    while remaining < 0.5 - 1e-6:
        parts.append("atempo=0.500")
        remaining /= 0.5
    if abs(remaining - 1.0) > 1e-4:
        parts.append(f"atempo={remaining:.6f}")
    return parts


SEAM_FADE = 0.008   # seconds of sound dipped on each side of a cut, so the join does not click


def _kept_ranges(cuts: List[Tuple[float, float]], length: float) -> List[Tuple[float, float]]:
    """What is left of 0..length once the (sorted, trim-relative) cuts are taken out, as (start, end) pieces longer than 20 ms."""
    out: List[Tuple[float, float]] = []
    at = 0.0
    for a, b in cuts:
        if a - at > 0.02:
            out.append((at, a))
        at = max(at, b)
    if length - at > 0.02:
        out.append((at, length))
    return out


def _cut_expression(cuts: List[Tuple[float, float]]) -> str:
    tests = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in cuts)
    return f"not({tests})"


# ─────────────────────────────────────────────────────────────
# Titles → ASS
# ─────────────────────────────────────────────────────────────
def _hex_to_ass(color: Optional[str], alpha: int = 0) -> str:
    text = _hex(color, "FFFFFF")
    r, g, b = text[0:2], text[2:4], text[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    total = int(sec)
    cs = int(round((sec - total) * 100))
    if cs >= 100:
        total += 1
        cs = 0
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\r\n", "\\N")
        .replace("\n", "\\N")
        .replace("\r", "\\N")
    )


def _title_events(item: Dict[str, Any], width: int, height: int, start: float, end: float) -> List[str]:
    """ASS events for one title, including its in-animation."""
    body = str(item.get("text") or "").strip()
    x = _clamp(item.get("x", 50), 0, 100) / 100.0
    y = _clamp(item.get("y", 50), 0, 100) / 100.0
    size_pct = _clamp(item.get("size", 6), 1.0, 60.0)
    font = str(item.get("font") or "Lalezar")
    if font not in TITLE_FONTS:
        font = "Lalezar"
    px = max(8, round(height * size_pct / 100.0 * FONT_CELL_RATIO.get(font, 1.5)))
    pos_x, pos_y = round(width * x), round(height * y)
    bold = 1 if item.get("bold", True) else 0
    outline = _clamp(item.get("outline", 3), 0, 20) * height / 720.0
    box = bool(item.get("box"))
    tags = [f"\\fn{font}", f"\\fs{px}", f"\\b{bold}", f"\\c{_hex_to_ass(item.get('color'))}"]
    if box:
        # BorderStyle 3: \3c is the box colour and \bord its padding.
        box_alpha = int(round((1.0 - _clamp(item.get("box_opacity", 0.85), 0, 1)) * 255))
        tags += [f"\\3c{_hex_to_ass(item.get('box_color') or '#000000')}", f"\\3a&H{box_alpha:02X}&",
                 f"\\bord{max(4.0, height * size_pct / 100.0 * 0.25):.1f}", "\\shad0"]
    else:
        tags += [f"\\3c{_hex_to_ass(item.get('outline_color') or '#000000')}", f"\\bord{outline:.1f}",
                 f"\\shad{max(0.0, outline * 0.6):.1f}"]
    anim = str(item.get("anim") or "none")
    dur_ms = int(max(0.1, end - start) * 1000)
    in_ms = min(450, dur_ms // 2)
    move = f"\\pos({pos_x},{pos_y})"
    if anim == "fade":
        tags.append(f"\\fad({in_ms},{min(350, dur_ms // 3)})")
    elif anim == "pop":
        tags += ["\\fscx0\\fscy0", f"\\t(0,{int(in_ms * 0.6)},\\fscx118\\fscy118)",
                 f"\\t({int(in_ms * 0.6)},{in_ms},\\fscx100\\fscy100)"]
    elif anim in ("slide_up", "slide_down"):
        off = round(height * 0.08) * (1 if anim == "slide_up" else -1)
        move = f"\\move({pos_x},{pos_y + off},{pos_x},{pos_y},0,{in_ms})"
        tags.append(f"\\fad({in_ms},200)")
    elif anim == "zoom":
        tags += ["\\fscx40\\fscy40", f"\\t(0,{in_ms},0.6,\\fscx100\\fscy100)", f"\\fad({in_ms // 2},200)"]
    elif anim == "spin":
        tags += ["\\frz-180\\fscx20\\fscy20", f"\\t(0,{in_ms},\\frz0\\fscx100\\fscy100)"]
    elif anim == "blink":
        step = 250
        tags += [f"\\t({i * step},{i * step + 1},\\alpha&H{'FF' if i % 2 else '00'}&)" for i in range(1, min(40, dur_ms // step))]
    head = "{" + "".join(tags) + move + "}"
    style = "Box" if box else "Title"

    if anim == "typewriter":
        # Word by word so Persian letter-joining inside each word survives.
        words = body.replace("\r", "").split(" ")
        total = max(1, len(words))
        reveal = min(dur_ms * 0.7, 180 * total)
        parts = []
        for i, word in enumerate(words):
            at = int(reveal * i / total)
            parts.append("{\\alpha&HFF&\\t(%d,%d,\\alpha&H00&)}%s" % (at, at + 1, _ass_escape(word)))
        text = " ".join(parts)
    else:
        text = _ass_escape(body)
    return [f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},{style},,0,0,0,,{head}{text}"]


def _write_titles(
    texts: List[Dict[str, Any]],
    width: int,
    height: int,
    trim_start: float,
    trim_end: float,
    ass_path: Path,
) -> None:
    """Render text titles to an ASS file so libass shapes Persian correctly.

    Title times are source seconds; the ASS runs on the trimmed stream, so
    everything is shifted by trim_start (cuts/speed apply later in the graph).
    """
    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {max(2, width)}",
        f"PlayResY: {max(2, height)}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Title,Lalezar,48,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,3,0,5,30,30,30,1",
        "Style: Box,Lalezar,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
        "-1,0,0,0,100,100,0,0,3,8,0,5,30,30,30,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text",
    ]
    events: List[str] = []
    span = max(0.1, trim_end - trim_start)
    for item in texts:
        if not str(item.get("text") or "").strip():
            continue
        start = _clamp(float(item.get("start", 0)) - trim_start, 0.0, span)
        end = _clamp(float(item.get("end", 0)) - trim_start, 0.0, span)
        if end > start:
            events.extend(_title_events(item, width, height, start, end))
    ass_path.write_text("\n".join(header + events) + "\n", encoding="utf-8")


# ─────────────────────────────────────────────────────────────
# Graph pieces
# ─────────────────────────────────────────────────────────────
def _write_subtitles(subtitles: Dict[str, Any], width: int, height: int, fps: float, start: float, end: float, out: Path) -> None:
    """Write the caption ASS for the final frame size, in the same clock as the picture at this point of the graph.

    Subtitles are drawn in the source-time half of the graph (before cuts and speed), so they ride
    along with every later cut, speed change and freeze like the picture does. That clock starts at
    the trim start, so captions are shifted back by it and captions outside the trimmed range are dropped.
    """
    from ass_engine import AssEngine

    shifted: List[Dict[str, Any]] = []
    for cap in subtitles.get("captions") or []:
        a, b = float(cap.get("start", 0)) - start, float(cap.get("end", 0)) - start
        if b <= 0 or a >= end - start:
            continue
        words = [{**w, "start": float(w.get("start", 0)) - start, "end": float(w.get("end", 0)) - start} for w in cap.get("words") or []]
        shifted.append({**cap, "start": max(0.0, a), "end": b, "words": words})
    AssEngine(video_w=int(width), video_h=int(height), fps=float(fps) or 30.0).generate(shifted, subtitles.get("preset") or {}, out)


def _canvas_size(canvas: Dict[str, Any], cw: int, ch: int) -> Optional[Tuple[int, int, str]]:
    """Canvas (W, H, mode) for an aspect change, or None to keep the frame."""
    ratio = CANVAS_RATIOS.get(str(canvas.get("ratio") or ""))
    if not ratio:
        return None
    mode = "fill" if canvas.get("fit") == "fill" else "fit"
    content = cw / max(1, ch)
    if abs(content - ratio) < 0.01:
        return None
    if mode == "fit":
        # Grow the canvas around the whole picture.
        if content > ratio:
            w, h = cw, cw / ratio
        else:
            w, h = ch * ratio, ch
    else:
        # Crop the picture so it covers the canvas.
        if content > ratio:
            w, h = ch * ratio, ch
        else:
            w, h = cw, cw / ratio
    # Never upscale: the canvas's long side stays the picture's long side.
    scale = min(1.0, max(cw, ch) / max(w, h))
    return _even(w * scale), _even(h * scale), mode


def _canvas_segments(src: str, canvas: Dict[str, Any], size: Tuple[int, int, str]) -> Tuple[List[str], str]:
    w, h, mode = size
    if mode == "fill":
        return [f"[{src}]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1[cv]"], "cv"
    bg = str(canvas.get("bg") or "blur")
    blur = 8 + _clamp(canvas.get("blur", 0.6), 0, 1) * 40
    if bg == "color":
        back = f"scale={w}:{h},drawbox=c=0x{_hex(canvas.get('color'), '000000')}:t=fill"
    elif bg == "black":
        back = f"scale={w}:{h},drawbox=c=black:t=fill"
    else:
        back = (f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
                f"gblur=sigma={blur:.1f},eq=brightness=-0.06:saturation=1.1")
    return [
        f"[{src}]split[cvf][cvb]",
        f"[cvb]{back},setsar=1[cvbg]",
        f"[cvf]scale={w}:{h}:force_original_aspect_ratio=decrease,setsar=1[cvfg]",
        "[cvbg][cvfg]overlay=(W-w)/2:(H-h)/2[cv]",
    ], "cv"


def _is_still(layer: Dict[str, Any]) -> bool:
    """True for a picture layer that never changes (PNG, JPEG ...): not a video, not an animated GIF."""
    return layer.get("kind") != "video" and Path(layer["path"]).suffix.lower() in IMAGE_EXTS


def _layer_input_args(layer: Dict[str, Any], length: float, fps: float) -> List[str]:
    """How a layer's file is opened. A still picture is read ONCE: `_layer_segments` sizes that one frame and then repeats it
    for the time it is on screen. (Opening it with `-loop 1` for the whole clip made ffmpeg decode and resize the same picture
    for every frame of the video, shown or not: six pictures on a 48 s clip cost 36 of the 42 seconds of the render.)"""
    path = Path(layer["path"])
    if layer.get("kind") == "video" or _is_still(layer):
        return ["-i", str(path)]
    # GIF / anything else: play as-is for the clip length.
    return ["-ignore_loop", "0", "-t", f"{length:.3f}", "-i", str(path)]


def _layer_segments(
    index: int, layer: Dict[str, Any], current: str, frame_w: int, timing: Timing, fps: float = 30.0,
) -> Tuple[List[str], str]:
    """The filters of one layer: size it, style it, and lay it over `current` between its start and end.

    Times are seconds after the trim start. A still picture is one frame: every per-pixel step (resize, colour key, rotate,
    opacity) runs on that frame once, then `loop` repeats the finished frame for exactly the time it is shown and `setpts`
    places those copies at `show_from`, so only the fades and the overlay itself are paid per frame, and only while visible.

    `push` gives a still a slow move, so it reads as a shot and not as a slide: the picture grows by that share of its size
    over its time on screen (0.06: six percent bigger at the end), or with a negative number starts that much bigger and
    settles. It grows about its own middle, which stays where `x`, `y` put it. `push_start` / `push_end` (seconds, like
    `start`) say over which time the move is measured when that is not the layer's own (a second layer continuing the first).
    """
    x = _clamp(layer.get("x", 50), 0, 100) / 100.0
    y = _clamp(layer.get("y", 50), 0, 100) / 100.0
    scale = _clamp(layer.get("scale", 25), 2, 200)
    opacity = _clamp(layer.get("opacity", 1), 0, 1)
    show_from = _clamp(float(layer.get("start", 0)) - timing.start, 0.0, timing.length)
    show_to = max(show_from + 0.05, _clamp(float(layer.get("end", timing.end)) - timing.start, 0.0, timing.length))
    pixels = max(8, _even(frame_w * scale / 100))
    chain: List[str] = []
    if layer.get("kind") == "video":
        trim_in = max(0.0, float(layer.get("trim_in") or 0.0))
        chain += [f"trim=start={trim_in:.3f}:duration={show_to - show_from:.3f}",
                  f"setpts=PTS-STARTPTS+{show_from:.3f}/TB"]
    chain += [f"scale={pixels}:-2", "format=rgba"]
    if layer.get("key_color"):
        sim = _clamp(layer.get("key_similarity", 0.3), 0.01, 1)
        chain.append(f"colorkey=0x{_hex(layer.get('key_color'), '00FF00')}:{sim:.3f}:0.08")
    if layer.get("hflip"):
        chain.append("hflip")
    rot = _clamp(layer.get("rotation", 0), -180, 180)
    if abs(rot) > 0.5:
        a = f"{rot:.2f}*PI/180"
        chain.append(f"rotate={a}:c=none:ow=rotw({a}):oh=roth({a})")
    if opacity < 0.999:
        chain.append(f"colorchannelmixer=aa={opacity:.3f}")
    still = _is_still(layer)
    push_scale = None
    if still:
        # The copies sit on the video's own frame times (k / fps), from the frame at or just before `show_from` to one past
        # `show_to`: a fade then has exactly the strength it should have on each frame of the video, not that of a moment earlier.
        first = int(math.floor(show_from * fps))
        copies = int(math.ceil(show_to * fps)) - first + 2
        chain += [f"loop=loop={copies}:size=1:start=0", "settb=AVTB", f"setpts=(N+{first})/({fps:.3f}*TB)"]
        push = _clamp(layer.get("push", 0), -0.3, 0.3)
        if abs(push) > 0.001:
            a = _clamp(float(layer.get("push_start", layer.get("start", 0))) - timing.start, -3600.0, timing.length) if layer.get("push_start") is not None else show_from
            b = _clamp(float(layer.get("push_end", layer.get("end", timing.end))) - timing.start, a + 0.05, 36000.0) if layer.get("push_end") is not None else show_to
            # 0 at the start of the move, 1 at its end; a pull-out runs the same move backwards.
            along = f"clip((t-{a:.3f})/{max(0.05, b - a):.3f},0,1)"
            grow = f"(1+{abs(push):.4f}*{along if push > 0 else f'(1-{along})'})"
            # Held back until after the fades: this scale changes the picture's width every frame (that is the move), and
            # `fade` refuses a stream whose size changes under it ("Frame size or format changed without filter graph
            # reinitialization"), which takes the whole export down with it.
            push_scale = f"scale=w='round({pixels}*{grow})':h=-1:eval=frame:flags=bilinear"
    fade_in = _clamp(layer.get("fade_in", 0), 0, 5)
    fade_out = _clamp(layer.get("fade_out", 0), 0, 5)
    if fade_in > 0.01:
        chain.append(f"fade=t=in:st={show_from:.3f}:d={fade_in:.3f}:alpha=1")
    if fade_out > 0.01:
        chain.append(f"fade=t=out:st={max(show_from, show_to - fade_out):.3f}:d={fade_out:.3f}:alpha=1")
    if push_scale:
        chain.append(push_scale)
    label = f"vo{index}"
    eof = ":eof_action=pass" if layer.get("kind") == "video" or still else ""
    return [
        f"[{index}:v]{','.join(chain)}[img{index}]",
        f"[{current}][img{index}]overlay="
        f"x=(main_w*{x:.4f})-(overlay_w/2):y=(main_h*{y:.4f})-(overlay_h/2){eof}:"
        f"enable='between(t,{show_from:.3f},{show_to:.3f})'[{label}]",
    ], label


def _video_encoder_args(fmt: str, quality: str, software: bool = False) -> List[str]:
    """Encoder settings for the export; `software` skips the card (a retry after a GPU refusal)."""
    q = {"high": 0, "medium": 1, "small": 2}.get(quality, 0)
    if fmt == "webm":
        return ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-row-mt", "1",
                "-crf", str([30, 36, 42][q]), "-b:v", "0", "-pix_fmt", "yuv420p"]
    # Exports must play in the app's own preview: prefer H.264 over HEVC
    # (Chrome cannot decode HEVC on most Linux systems).
    if not software and "h264_nvenc" in _available_encoders():
        return ["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", str([20, 26, 32][q]),
                "-b:v", "0", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str([20, 25, 30][q]), "-pix_fmt", "yuv420p"]


def output_suffix(edit: Dict[str, Any]) -> str:
    fmt = str((edit.get("output") or {}).get("format") or "mp4")
    return "." + (fmt if fmt in OUTPUT_FORMATS else "mp4")


# ─────────────────────────────────────────────────────────────
# Command builder
# ─────────────────────────────────────────────────────────────
def _basic_look_filters(look: Dict[str, Any]) -> List[str]:
    """The brightness / contrast / saturation / blur / vignette sliders as ffmpeg filters (missing keys are neutral)."""
    look = {**DEFAULT_LOOK, **(look or {})}
    out: List[str] = []
    brightness = _clamp(look.get("brightness", 0), -0.8, 0.8)
    contrast = _clamp(look.get("contrast", 1), 0.2, 3.0)
    saturation = _clamp(look.get("saturation", 1), 0.0, 3.0)
    eff_sat = saturation * (1.0 - _clamp(look.get("grayscale", 0), 0.0, 1.0))
    if abs(brightness) > 0.001 or abs(contrast - 1.0) > 0.001 or abs(eff_sat - 1.0) > 0.001:
        out.append(f"eq=brightness={brightness:.4f}:contrast={contrast:.4f}:saturation={eff_sat:.4f}")
    blur = _clamp(look.get("blur", 0), 0.0, 40.0)
    if blur > 0.01:
        out.append(f"gblur=sigma={blur:.2f}")
    vignette = _clamp(look.get("vignette", 0), 0.0, 1.0)
    if vignette > 0.01:
        out.append(f"vignette={math.pi / 5.0 * vignette:.4f}")
    return out


def _fx_range_segments(ranges: Any, current: str, frame_w: int, frame_h: int, trim_start: float, length: float) -> Tuple[List[str], str]:
    """Filters that act on part of the footage only.

    Each range is {start, end, filters, look, look_strength, adjust, effects} in source seconds. The graph is
    split in two, one copy gets the filters, and the copy is laid over the original only between the range's
    times, so any filter chain works for a part of the clip, not just those that take a timeline switch.
    `t` here is trim-relative, hence the shift by the trim start. At most 8 ranges.
    """
    segments: List[str] = []
    for i, item in enumerate((ranges or [])[:8]):
        try:
            a = _clamp(float(item.get("start")) - trim_start, 0.0, length)
            b = _clamp(float(item.get("end")) - trim_start, 0.0, length)
        except (TypeError, ValueError, AttributeError):
            continue
        if b - a < 0.1:
            continue
        chain = _basic_look_filters(item.get("filters") or {})
        chain += look_filters(item.get("look"), _clamp(item.get("look_strength", 1.0), 0, 1))
        chain += adjust_filters(item.get("adjust"))
        chain += video_effect_filters(item.get("effects"), frame_w, frame_h, length)
        if not chain:
            continue
        segments.append(
            f"[{current}]split[fa{i}][fb{i}];[fb{i}]{','.join(chain)}[ff{i}];"
            f"[fa{i}][ff{i}]overlay=enable='between(t,{a:.3f},{b:.3f})':eof_action=pass[fr{i}]"
        )
        current = f"fr{i}"
    return segments, current


def build_edit_command(
    video_path: Path,
    output_path: Path,
    edit: Dict[str, Any],
    overlays: List[Dict[str, Any]],
    duration: float,
    ass_path: Optional[Path] = None,
    tracks: Optional[List[Dict[str, Any]]] = None,
    software: bool = False,
) -> List[str]:
    """Build the ffmpeg command. When ``ass_path`` is given and the edit has
    titles, the ASS file is (re)written there for the final frame size."""
    info = probe_media(video_path)
    width, height, has_audio = info["width"], info["height"], info["has_audio"]
    src_fps = info["fps"]
    timing = Timing(edit, duration)
    if timing.base <= 0.06:
        raise ValueError("The edit leaves no footage — relax the trim or the cuts.")

    output = edit.get("output") or {}
    fmt = str(output.get("format") or "mp4")
    if fmt not in OUTPUT_FORMATS:
        fmt = "mp4"
    audio_only = fmt in ("mp3", "wav")
    quality = str(output.get("quality") or "high")
    out_fps = float(output.get("fps") or 0) or 0.0
    if fmt == "gif":
        out_fps = min(out_fps or 15.0, 24.0)
    work_fps = out_fps or src_fps

    tracks = tracks or []
    length = timing.length
    # Where the input starts without dropping the sound that comes before the first picture frame (see `Opening`).
    open_at = opening(timing.start, picture_lead(video_path))
    cmd = ["ffmpeg", "-y", *open_at.input_args(length), "-i", str(video_path)]
    layers = [] if audio_only else overlays
    for layer in layers:
        cmd.extend(_layer_input_args(layer, length, src_fps))
    track_base = 1 + len(layers)
    usable_tracks: List[Dict[str, Any]] = []
    for track in tracks:
        delay = timing.map_time(float(track.get("start", timing.start)))
        if delay >= timing.final - 0.05:
            continue
        usable_tracks.append({**track, "_delay": delay})
        if track.get("loop"):
            cmd.extend(["-stream_loop", "-1"])
        cmd.extend(["-i", str(track["path"])])

    if audio_only and not has_audio and not usable_tracks:
        raise ValueError("There is no sound to export — the clip is silent and no audio tracks were added.")

    segments: List[str] = []
    picture_in = "0:v"
    picture_head = open_at.video_head()
    if picture_head and not audio_only:
        segments.append(f"[0:v]{picture_head}[vh]")
        picture_in = "vh"
    current = picture_in
    frame_w, frame_h = width, height

    if not audio_only:
        # ── Source-time stage ──
        rotate = int(round(float(edit.get("rotate") or 0))) % 360
        crop = {**DEFAULT_CROP, **(edit.get("crop") or {})}
        crop_x = _clamp(crop.get("x", 0), 0, 98)
        crop_w = _clamp(crop.get("w", 100), 2, 100 - crop_x)
        crop_y = _clamp(crop.get("y", 0), 0, 98)
        crop_h = _clamp(crop.get("h", 100), 2, 100 - crop_y)
        look = {**DEFAULT_LOOK, **(edit.get("filters") or {})}

        base: List[str] = []
        if edit.get("stabilize"):
            base.append("deshake=rx=32:ry=32:edge=mirror")
        has_crop = crop_x > 0.01 or crop_y > 0.01 or crop_w < 99.99 or crop_h < 99.99
        if has_crop:
            base.append(
                f"crop={_even(width * crop_w / 100)}:{_even(height * crop_h / 100)}"
                f":{_even(width * crop_x / 100)}:{_even(height * crop_y / 100)}"
            )
            cw, ch = _even(width * crop_w / 100), _even(height * crop_h / 100)
        else:
            if width % 2 or height % 2:
                base.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")
            cw, ch = _even(width), _even(height)
        if rotate == 90:
            base.append("transpose=1")
        elif rotate == 180:
            base.extend(["hflip", "vflip"])
        elif rotate == 270:
            base.append("transpose=2")
        if edit.get("hflip"):
            base.append("hflip")
        if edit.get("vflip"):
            base.append("vflip")
        frame_w, frame_h = (ch, cw) if rotate in (90, 270) else (cw, ch)

        base += _basic_look_filters(look)
        base += look_filters(edit.get("look"), _clamp(edit.get("look_strength", 1.0), 0, 1))
        base += adjust_filters(edit.get("adjust"))
        base += video_effect_filters(edit.get("effects"), frame_w, frame_h, length)
        base += zoom_moment_filters(edit.get("zooms"), timing.start, frame_w, frame_h)
        if base:
            segments.append(f"[{picture_in}]{','.join(base)}[vb0]")
            current = "vb0"
        # User or AI made effect nodes run after the built-in look and effects.
        fx_segments, current = custom_fx.segments(edit.get("custom_fx"), current, frame_w, frame_h)
        segments += fx_segments
        range_segments, current = _fx_range_segments(edit.get("fx_ranges"), current, frame_w, frame_h, timing.start, timing.length)
        segments += range_segments

        canvas = edit.get("canvas") or {}
        size = _canvas_size(canvas, frame_w, frame_h)
        if size:
            canvas_segs, current = _canvas_segments(current, canvas, size)
            segments += canvas_segs
            frame_w, frame_h = size[0], size[1]

        for index, layer in enumerate(layers, start=1):
            layer_segs, current = _layer_segments(index, layer, current, frame_w, timing, src_fps)
            segments += layer_segs

        texts = [t for t in (edit.get("texts") or []) if str(t.get("text") or "").strip()]
        if ass_path is not None and texts:
            _write_titles(texts, frame_w, frame_h, timing.start, timing.end, ass_path)
            segments.append(
                f"[{current}]ass=filename={_filter_path(ass_path)}:fontsdir={_filter_path(FONTS_DIR)}[vt]"
            )
            current = "vt"

        subtitles = edit.get("subtitles") or {}
        if ass_path is not None and subtitles.get("captions"):
            sub_ass = ass_path.with_suffix(".subs.ass")
            _write_subtitles(subtitles, frame_w, frame_h, src_fps, timing.start, timing.end, sub_ass)
            segments.append(
                f"[{current}]ass=filename={_filter_path(sub_ass)}:fontsdir={_filter_path(FONTS_DIR)}[vs]"
            )
            current = "vs"

        post: List[str] = []
        if timing.cuts:
            post.append(f"select='{_cut_expression(timing.cuts)}'")
            post.append("setpts=N/FRAME_RATE/TB")
        if abs(timing.speed - 1.0) > 1e-4:
            post.append(f"setpts=PTS/{timing.speed:.6f}")

        # ── Output-time stage ──
        if abs(timing.speed - 1.0) > 1e-4 or timing.freezes or out_fps:
            post.append(f"fps={work_fps:.3f}")
        if timing.freezes:
            # Latest first so earlier frame indices stay valid.
            for at, hold in sorted(timing.freezes, reverse=True):
                idx = max(0, int(round(at * work_fps)))
                post.append(f"loop=loop={max(1, int(round(hold * work_fps)))}:size=1:start={idx}")
            post.append("setpts=N/FRAME_RATE/TB")
        post += cut_transition_filters(str(edit.get("transition") or "none"), timing.junctions(), frame_w, frame_h)
        if post:
            segments.append(f"[{current}]{','.join(post)}[vp]")
            current = "vp"

        if timing.playback == "reverse":
            segments.append(f"[{current}]reverse[vr]")
            current = "vr"
        elif timing.playback == "boomerang":
            segments.append(f"[{current}]split[bf][bb];[bb]reverse[br];[bf][br]concat=n=2:v=1:a=0[vr]")
            current = "vr"

        final: List[str] = []
        vfade_in = _clamp(edit.get("vfade_in", 0), 0, 10)
        vfade_out = _clamp(edit.get("vfade_out", 0), 0, 10)
        if vfade_in > 0.01:
            final.append(f"fade=t=in:st=0:d={min(vfade_in, timing.final):.3f}")
        if vfade_out > 0.01:
            final.append(f"fade=t=out:st={max(0.0, timing.final - vfade_out):.3f}:d={min(vfade_out, timing.final):.3f}")
        res = int(output.get("resolution") or 0) if str(output.get("resolution") or "").isdigit() else 0
        if fmt == "gif":
            res = min(res or 480, 720)
        if res:
            final.append(
                f"scale='if(lt(iw,ih),{res},-2)':'if(lt(iw,ih),-2,{res})':flags=lanczos"
            )
        if fmt == "gif":
            final.append(f"fps={work_fps:.3f}")
            final.append("split[gf0][gf1];[gf0]palettegen=stats_mode=diff[gpal];[gf1][gpal]paletteuse=dither=bayer:bayer_scale=4")
        else:
            final.append("format=yuv420p")
        segments.append(f"[{current}]{','.join(final)}[vout]")
        current = "vout"

    # ── Audio ──
    audio_label = None
    if fmt != "gif":
        sound_in = "0:a"
        sound_head = open_at.audio_head()
        if sound_head and has_audio:
            segments.append(f"[0:a]{sound_head}[ah]")
            sound_in = "ah"
        audio_label = _audio_graph(segments, edit, timing, has_audio, usable_tracks, track_base, sound_in)

    cmd.extend(["-filter_complex", ";".join(segments)])
    if not audio_only:
        cmd.extend(["-map", f"[{current}]"])
    if audio_label and fmt != "gif":
        cmd.extend(["-map", f"[{audio_label}]"])
        if fmt == "mp3":
            cmd.extend(["-c:a", "libmp3lame", "-b:a", "192k"])
        elif fmt == "wav":
            cmd.extend(["-c:a", "pcm_s16le"])
        elif fmt == "webm":
            cmd.extend(["-c:a", "libopus", "-b:a", "160k"])
        else:
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.append("-an")
    if audio_only:
        cmd.append("-vn")
    elif fmt == "gif":
        cmd.extend(["-loop", "0"])
    else:
        cmd.extend(_video_encoder_args(fmt, quality, software=software))
        if fmt == "mp4":
            cmd.extend(["-movflags", "+faststart"])
    cmd.extend(["-t", f"{timing.final + 0.05:.3f}", str(output_path)])
    return cmd


def _audio_graph(
    segments: List[str], edit: Dict[str, Any], timing: Timing, has_audio: bool,
    tracks: List[Dict[str, Any]], track_base: int, sound_in: str = "0:a",
) -> Optional[str]:
    """Append the audio filters to ``segments`` and return the output label. ``sound_in`` is the label of the video
    file's own sound: ``0:a``, or the head-trimmed copy of it when the input is read from its very beginning."""
    if not has_audio and not tracks:
        return None
    fmt = f"aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo"
    gain = _clamp(edit.get("volume", 1.0), 0.0, 4.0)
    fade_in = _clamp(edit.get("fade_in") or 0.0, 0.0, 60.0)
    fade_out = _clamp(edit.get("fade_out") or 0.0, 0.0, 60.0)

    if has_audio:
        chain = [fmt]
        source = f"[{sound_in}]"
        keeps = _kept_ranges(timing.cuts, timing.length) if timing.cuts else []
        if len(keeps) > 1:
            # Each kept piece is cut out on its own and joined with a few milliseconds of fade on the joined edges. A plain
            # select would put two pieces of a voice next to each other at whatever level each happens to have: a click.
            names = "".join(f"[ks{i}]" for i in range(len(keeps)))
            segments.append(f"[{sound_in}]{fmt},asplit={len(keeps)}{names}")
            for i, (a, b) in enumerate(keeps):
                fades = ""
                if i > 0:
                    fades += f",afade=t=in:st=0:d={SEAM_FADE:.3f}"
                if i < len(keeps) - 1:
                    fades += f",afade=t=out:st={max(0.0, b - a - SEAM_FADE):.4f}:d={SEAM_FADE:.3f}"
                segments.append(f"[ks{i}]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS{fades}[kp{i}]")
            segments.append("".join(f"[kp{i}]" for i in range(len(keeps))) + f"concat=n={len(keeps)}:v=0:a=1[acut]")
            source = "[acut]"
        elif timing.cuts:
            chain += [f"aselect='{_cut_expression(timing.cuts)}'", "asetpts=N/SR/TB"]
        chain += _atempo_chain(timing.speed)
        fx = edit.get("audio_fx") or {}
        chain += audio_fx_chain(fx, SAMPLE_RATE)
        tempo = audio_tempo_factor(fx.get("preset"))
        if abs(tempo - 1.0) > 1e-3:
            # The clip's own sound must stay in sync with the picture.
            chain += _atempo_chain(1.0 / tempo) or [f"atempo={1.0 / tempo:.5f}"]
        if gain <= 0.001:
            chain.append("volume=0")
        elif abs(gain - 1.0) > 1e-4:
            chain.append(f"volume={gain:.3f}")
            if gain > 1.0:
                chain.append("alimiter=limit=0.989:level=disabled")
        chain.append(fmt)
        segments.append(f"{source}{','.join(chain)}[ao0]")
    else:
        segments.append(f"anullsrc=r={SAMPLE_RATE}:cl=stereo,atrim=0:{timing.base:.3f}[ao0]")
    current = "ao0"

    if timing.freezes:
        # Hold the sound silent while the picture is frozen.
        points = [at for at, _ in timing.freezes]
        pieces = len(points) + 1
        outs = "".join(f"[fz{i}]" for i in range(pieces))
        segments.append(f"[{current}]asplit={pieces}{outs}")
        concat_in = ""
        bounds = [0.0] + points + [None]
        for i in range(pieces):
            a, b = bounds[i], bounds[i + 1]
            trim = f"atrim=start={a:.3f}" + (f":end={b:.3f}" if b is not None else "")
            segments.append(f"[fz{i}]{trim},asetpts=PTS-STARTPTS[fzp{i}]")
            concat_in += f"[fzp{i}]"
            if i < len(points):
                segments.append(f"anullsrc=r={SAMPLE_RATE}:cl=stereo,atrim=0:{timing.freezes[i][1]:.3f},{fmt}[fzs{i}]")
                concat_in += f"[fzs{i}]"
        segments.append(f"{concat_in}concat=n={pieces * 2 - 1}:v=0:a=1[afz]")
        current = "afz"

    if timing.playback == "reverse":
        segments.append(f"[{current}]areverse[arv]")
        current = "arv"
    elif timing.playback == "boomerang":
        segments.append(f"[{current}]asplit[abf][abb];[abb]areverse[abr];[abf][abr]concat=n=2:v=0:a=1[arv]")
        current = "arv"

    fades: List[str] = []
    if fade_in > 0.01:
        fades.append(f"afade=t=in:st=0:d={min(fade_in, timing.final):.3f}")
    if fade_out > 0.01:
        fades.append(f"afade=t=out:st={max(0.0, timing.final - fade_out):.3f}:d={min(fade_out, timing.final):.3f}")
    if fades:
        segments.append(f"[{current}]{','.join(fades)}[afd]")
        current = "afd"
    if not tracks:
        return current

    ducked = [t for t in tracks if t.get("duck") and has_audio]
    if ducked:
        outs = "".join(f"[sc{i}]" for i in range(len(ducked) + 1))
        segments.append(f"[{current}]asplit={len(ducked) + 1}{outs}")
        current = "sc0"
    mix = [f"[{current}]"]
    duck_i = 0
    for n, track in enumerate(tracks):
        idx = track_base + n
        trim_in = max(0.0, float(track.get("trim_in") or 0.0))
        remaining = max(0.05, timing.final - track["_delay"])
        use = min(remaining, _clamp(track.get("duration") or remaining, 0.05, 3600.0))
        chain = [f"atrim=start={trim_in:.3f}", "asetpts=PTS-STARTPTS", fmt]
        chain += audio_fx_chain(track.get("fx") or {}, SAMPLE_RATE)
        rate = _clamp(track.get("speed", 1.0), 0.5, 2.0)
        chain += _atempo_chain(rate) if rate < 1 else ([f"atempo={rate:.4f}"] if abs(rate - 1) > 1e-3 else [])
        chain.append(f"atrim=0:{use:.3f}")
        vol = _clamp(track.get("volume", 1.0), 0.0, 4.0)
        if abs(vol - 1.0) > 1e-3:
            chain.append(f"volume={vol:.3f}")
        t_in = _clamp(track.get("fade_in", 0), 0, 30)
        t_out = _clamp(track.get("fade_out", 0), 0, 30)
        if t_in > 0.01:
            chain.append(f"afade=t=in:st=0:d={min(t_in, use):.3f}")
        if t_out > 0.01:
            chain.append(f"afade=t=out:st={max(0.0, use - t_out):.3f}:d={min(t_out, use):.3f}")
        delay_ms = int(round(track["_delay"] * 1000))
        if delay_ms > 0:
            chain.append(f"adelay={delay_ms}:all=1")
        chain.append(fmt)
        label = f"tr{n}"
        segments.append(f"[{idx}:a]{','.join(chain)}[{label}]")
        if track.get("duck") and has_audio:
            duck_i += 1
            amount = _clamp(track.get("duck_amount", 0.7), 0.1, 1.0)
            segments.append(
                f"[{label}][sc{duck_i}]sidechaincompress=threshold=0.02:ratio={2 + amount * 14:.1f}:"
                f"attack=20:release=400:makeup=1[{label}d]"
            )
            label = f"{label}d"
        mix.append(f"[{label}]")
    segments.append(
        f"{''.join(mix)}amix=inputs={len(mix)}:duration=first:normalize=0:dropout_transition=0,"
        f"alimiter=limit=0.97:level=disabled[amix]"
    )
    return "amix"


# ─────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────
def export_edit(
    video_path: str | Path,
    output_path: str | Path,
    edit: Dict[str, Any],
    overlays: List[Dict[str, Any]],
    duration: float,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    tracks: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    video_path = Path(video_path).resolve()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    usable: List[Dict[str, Any]] = []
    for overlay in overlays:
        path = Path(str(overlay.get("path") or "")).resolve()
        if path.is_file():
            usable.append({**overlay, "path": path})
    usable_tracks: List[Dict[str, Any]] = []
    for track in tracks or []:
        path = Path(str(track.get("path") or "")).resolve()
        if path.is_file() and not track.get("muted"):
            usable_tracks.append({**track, "path": path})

    ass_path = output_path.with_suffix(".titles.ass")

    def encode(software: bool) -> Tuple[bool, str]:
        """Encode once; returns `(finished, last lines of ffmpeg's error output)`."""
        cmd = build_edit_command(video_path, output_path, edit, usable, duration, ass_path, usable_tracks, software=software)
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
        )
        stderr: List[str] = []
        out_duration = estimate_output_duration(edit, duration)
        try:
            while True:
                line = proc.stderr.readline() if proc.stderr else ""
                if not line:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.01)
                    continue
                stderr.append(line)
                match = PROGRESS_RE.search(line)
                if match and progress_callback:
                    current = _time_to_seconds(match.group("time"))
                    frame = FRAME_RE.search(line)
                    progress_callback({
                        "stage": "editing",
                        "percent": min(99.9, round(current / out_duration * 100.0, 1)),
                        "fps": float(frame.group(2)) if frame else 0.0,
                        "speed": match.group("speed"),
                    })
            return proc.wait() == 0, "".join(stderr[-25:])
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

    try:
        done, why = encode(software=False)
        fmt = str((edit.get("output") or {}).get("format") or "mp4")
        if not done and fmt not in ("webm", "gif") and "h264_nvenc" in _available_encoders() and hwenc.gpu_failed(why):
            # The card can pass the startup probe and still refuse a real export when a local model is loaded into
            # it. The export still has to happen, so it is encoded on the processor; the result is the same.
            if progress_callback:
                progress_callback({"stage": "editing", "percent": 0.0,
                                   "message": "graphics card busy; encoding on the processor"})
            output_path.unlink(missing_ok=True)
            done, why = encode(software=True)
        if not done:
            # A failed encode leaves a partial file at the final path (ffmpeg writes it in place); nobody should
            # be handed that as a finished video, and the next export's size check would read it as real.
            output_path.unlink(missing_ok=True)
            raise RuntimeError("Edit export failed:\n" + why)
        if not output_path.is_file() or output_path.stat().st_size < 512:
            raise RuntimeError("Edit export produced an empty file:\n" + why)
        if progress_callback:
            progress_callback({"stage": "editing", "percent": 100.0})
        return output_path
    finally:
        for leftover in (ass_path, ass_path.with_suffix(".subs.ass")):
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass
