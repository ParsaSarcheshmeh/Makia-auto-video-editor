#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
effects.py — Catalog and ffmpeg filter builders for looks, effects and audio FX.

The studio keeps every creative choice as plain data (ids + numbers) and this
module turns that data into ffmpeg filter strings. Nothing here runs ffmpeg:
editor.py stitches the returned pieces into one filtergraph.

Three families live here:

* **Looks** — one-tap colour grades (CapCut "Filters", Instagram looks). Each
  look is a short list of filters plus a CSS approximation so the browser
  preview can show roughly the same grade without rendering.
* **Video effects** — grain, VHS, glitch, pixelate, mirror, zoom, shake …
  Each takes an intensity 0..1.
* **Audio FX** — voice changer presets (chipmunk, robot, telephone …) plus a
  3-band EQ, used both for the original sound and for every added track.

Rule every builder keeps: the returned filters never change the frame size or
the stream length (except where documented), so they can be dropped anywhere
in a chain without breaking later overlay coordinates.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

# ─────────────────────────────────────────────────────────────
# Looks (colour grade presets)
# ─────────────────────────────────────────────────────────────
# "filters" is the ffmpeg chain, "css" is the preview approximation.
LOOKS: Dict[str, Dict[str, Any]] = {
    "none": {"name": "Original", "group": "Basic", "filters": [], "css": ""},
    "vivid": {
        "name": "Vivid", "group": "Basic",
        "filters": ["eq=saturation=1.45:contrast=1.08"],
        "css": "saturate(1.45) contrast(1.08)",
    },
    "bright": {
        "name": "Bright", "group": "Basic",
        "filters": ["eq=brightness=0.06:gamma=1.12:saturation=1.1"],
        "css": "brightness(1.12) saturate(1.1)",
    },
    "punch": {
        "name": "Punch", "group": "Basic",
        "filters": ["curves=preset=strong_contrast", "eq=saturation=1.2"],
        "css": "contrast(1.35) saturate(1.2)",
    },
    "warm": {
        "name": "Warm", "group": "Tone",
        "filters": ["colortemperature=temperature=4300:mix=0.9", "eq=saturation=1.08"],
        "css": "sepia(0.25) saturate(1.15) hue-rotate(-8deg)",
    },
    "cool": {
        "name": "Cool", "group": "Tone",
        "filters": ["colortemperature=temperature=9000:mix=0.9"],
        "css": "saturate(0.95) hue-rotate(12deg) brightness(1.03)",
    },
    "golden": {
        "name": "Golden Hour", "group": "Tone",
        "filters": ["colorbalance=rs=0.08:gs=0.03:bs=-0.08:rm=0.1:gm=0.04:bm=-0.1", "eq=saturation=1.2:gamma=1.05"],
        "css": "sepia(0.35) saturate(1.3) brightness(1.05)",
    },
    "sunset": {
        "name": "Sunset", "group": "Tone",
        "filters": ["colorbalance=rs=0.15:bs=-0.05:rm=0.12:gm=-0.04:bh=-0.1", "eq=saturation=1.25"],
        "css": "sepia(0.3) saturate(1.5) hue-rotate(-15deg)",
    },
    "cinematic": {
        "name": "Cinematic", "group": "Film",
        # Teal shadows, orange highlights — the blockbuster grade.
        "filters": ["colorbalance=rs=-0.12:gs=0.02:bs=0.14:rh=0.12:gh=0.03:bh=-0.12", "eq=contrast=1.1:saturation=1.1"],
        "css": "contrast(1.12) saturate(1.1) sepia(0.12) hue-rotate(-6deg)",
    },
    "moody": {
        "name": "Moody", "group": "Film",
        "filters": ["curves=preset=darker", "eq=saturation=0.8:contrast=1.1"],
        "css": "brightness(0.82) saturate(0.8) contrast(1.1)",
    },
    "matte": {
        "name": "Matte Fade", "group": "Film",
        # Lifted blacks + softened whites.
        "filters": ["curves=all='0/0.12 0.5/0.52 1/0.92'", "eq=saturation=0.9"],
        "css": "contrast(0.85) brightness(1.05) saturate(0.9)",
    },
    "vintage": {
        "name": "Vintage", "group": "Film",
        "filters": ["curves=preset=vintage", "noise=alls=6:allf=t"],
        "css": "sepia(0.45) contrast(0.95) saturate(0.85)",
    },
    "kodak": {
        "name": "Film 1985", "group": "Film",
        "filters": ["curves=r='0/0.05 0.5/0.55 1/0.95':g='0/0.03 0.5/0.5 1/0.93':b='0/0.1 0.5/0.45 1/0.85'", "eq=saturation=1.1"],
        "css": "sepia(0.3) contrast(0.95) saturate(1.1)",
    },
    "cross": {
        "name": "Cross Process", "group": "Film",
        "filters": ["curves=preset=cross_process"],
        "css": "saturate(1.4) hue-rotate(-20deg) contrast(1.1)",
    },
    "noir": {
        "name": "Noir B&W", "group": "Mono",
        "filters": ["hue=s=0", "curves=preset=strong_contrast"],
        "css": "grayscale(1) contrast(1.4)",
    },
    "mono": {
        "name": "Soft Mono", "group": "Mono",
        "filters": ["hue=s=0", "eq=contrast=0.95:brightness=0.03"],
        "css": "grayscale(1) contrast(0.95) brightness(1.03)",
    },
    "sepia": {
        "name": "Sepia", "group": "Mono",
        "filters": ["colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131"],
        "css": "sepia(1)",
    },
    "cyber": {
        "name": "Cyber Neon", "group": "Creative",
        "filters": ["hue=h=25:s=1.5", "curves=preset=increase_contrast"],
        "css": "hue-rotate(25deg) saturate(1.6) contrast(1.2)",
    },
    "pastel": {
        "name": "Pastel", "group": "Creative",
        "filters": ["eq=saturation=0.7:brightness=0.07:contrast=0.9", "colorbalance=rm=0.05:bm=0.06"],
        "css": "saturate(0.7) brightness(1.1) contrast(0.9)",
    },
    "dream": {
        "name": "Dreamy Glow", "group": "Creative",
        # Soft bloom: blend a blurred copy over the image.
        "filters": ["split[dg0][dg1];[dg1]gblur=sigma=12[dg2];[dg0][dg2]blend=all_mode=screen:all_opacity=0.45"],
        "css": "brightness(1.12) contrast(0.9) saturate(1.1)",
    },
    "lomo": {
        "name": "Lomo", "group": "Creative",
        "filters": ["curves=preset=increase_contrast", "eq=saturation=1.35", "vignette=PI/4"],
        "css": "contrast(1.25) saturate(1.35)",
    },
    "negative": {
        "name": "Negative", "group": "Creative",
        "filters": ["negate"],
        "css": "invert(1)",
    },
    "night": {
        "name": "Night Vision", "group": "Creative",
        "filters": ["hue=s=0", "colorchannelmixer=rr=0.2:gg=1.1:bb=0.2", "noise=alls=18:allf=t"],
        "css": "grayscale(1) sepia(1) hue-rotate(70deg) saturate(3)",
    },
}


def look_filters(look_id: str | None, strength: float = 1.0) -> List[str]:
    """Filters for a look. Strength < 1 blends the graded image with the original.

    Blending needs a split/blend pair, so the result is one filter string that
    may contain labels — it is still a single "stage" for the caller.
    """
    look = LOOKS.get(str(look_id or "none"))
    if not look or not look["filters"]:
        return []
    strength = max(0.0, min(1.0, float(strength)))
    if strength <= 0.01:
        return []
    chain = ",".join(look["filters"])
    if strength >= 0.99 or "[" in chain:
        return list(look["filters"])
    return [
        f"split[lk0][lk1];[lk1]{chain}[lk2];"
        f"[lk0][lk2]blend=all_mode=normal:all_opacity={strength:.3f}"
    ]


# ─────────────────────────────────────────────────────────────
# Fine adjustments (beyond the basic brightness/contrast sliders)
# ─────────────────────────────────────────────────────────────
DEFAULT_ADJUST: Dict[str, float] = {
    "temperature": 0.0,   # -1 cold .. +1 warm
    "tint": 0.0,          # -1 green .. +1 magenta
    "hue": 0.0,           # degrees -180..180
    "vibrance": 0.0,      # -1..1
    "gamma": 1.0,         # 0.5..2
    "sharpen": 0.0,       # 0..1
    "fade": 0.0,          # 0..1 lifted blacks
    "highlights": 0.0,    # -1..1
    "shadows": 0.0,       # -1..1
}


def adjust_filters(adjust: Dict[str, Any] | None) -> List[str]:
    a = {**DEFAULT_ADJUST, **(adjust or {})}
    out: List[str] = []
    temp = _num(a["temperature"], -1, 1)
    if abs(temp) > 0.01:
        # 6500K is neutral; warm moves toward 3500K, cold toward 11000K.
        kelvin = 6500 - temp * 3000 if temp > 0 else 6500 - temp * 4500
        out.append(f"colortemperature=temperature={kelvin:.0f}")
    tint = _num(a["tint"], -1, 1)
    if abs(tint) > 0.01:
        g = -0.25 * tint
        out.append(f"colorbalance=gs={g:.3f}:gm={g:.3f}:gh={g:.3f}")
    hue = _num(a["hue"], -180, 180)
    if abs(hue) > 0.5:
        out.append(f"hue=h={hue:.1f}")
    vib = _num(a["vibrance"], -1, 1)
    if abs(vib) > 0.01:
        out.append(f"vibrance=intensity={vib:.3f}")
    gamma = _num(a["gamma"], 0.4, 2.5)
    if abs(gamma - 1.0) > 0.01:
        out.append(f"eq=gamma={gamma:.3f}")
    hi = _num(a["highlights"], -1, 1)
    sh = _num(a["shadows"], -1, 1)
    fade = _num(a["fade"], 0, 1)
    if abs(hi) > 0.01 or abs(sh) > 0.01 or fade > 0.01:
        # One curve carries shadows (low point), highlights (high point) and
        # the matte fade (lifted black level).
        black = 0.18 * fade
        low = min(0.95, max(0.02, 0.25 + 0.12 * sh))
        high = min(0.98, max(0.3, 0.75 + 0.12 * hi))
        out.append(f"curves=all='0/{black:.3f} 0.25/{low:.3f} 0.75/{high:.3f} 1/1'")
    sharp = _num(a["sharpen"], 0, 1)
    if sharp > 0.01:
        out.append(f"unsharp=5:5:{0.4 + sharp * 1.6:.2f}:5:5:0")
    return out


# ─────────────────────────────────────────────────────────────
# Video effects (intensity 0..1 each)
# ─────────────────────────────────────────────────────────────
VIDEO_EFFECTS: Dict[str, Dict[str, str]] = {
    "grain": {"name": "Film Grain", "group": "Texture", "css": "contrast(1.05)"},
    "vhs": {"name": "VHS", "group": "Retro", "css": "saturate(1.3) contrast(1.1) blur(0.4px)"},
    "glitch": {"name": "RGB Glitch", "group": "Retro", "css": "saturate(1.4) hue-rotate(8deg)"},
    "pixelate": {"name": "Pixelate", "group": "Stylize", "css": "contrast(1.1)"},
    "posterize": {"name": "Posterize", "group": "Stylize", "css": "contrast(1.4) saturate(1.3)"},
    "sketch": {"name": "Sketch", "group": "Stylize", "css": "grayscale(1) contrast(2) brightness(1.3)"},
    "edges": {"name": "Neon Edges", "group": "Stylize", "css": "contrast(1.8) saturate(2) invert(0.1)"},
    "mirror": {"name": "Mirror", "group": "Layout", "css": ""},
    "zoomin": {"name": "Slow Zoom In", "group": "Motion", "css": ""},
    "zoomout": {"name": "Slow Zoom Out", "group": "Motion", "css": ""},
    "shake": {"name": "Camera Shake", "group": "Motion", "css": ""},
    "blurbg": {"name": "Soft Focus", "group": "Texture", "css": "blur(1.2px) brightness(1.05)"},
    "sharpen": {"name": "Crisp", "group": "Texture", "css": "contrast(1.1)"},
    "rainbow": {"name": "Rainbow Cycle", "group": "Creative", "css": "hue-rotate(90deg)"},
    "strobe": {"name": "Strobe", "group": "Creative", "css": ""},
}


def video_effect_filters(
    effects: Dict[str, Any] | None, width: int, height: int, duration: float,
) -> List[str]:
    """Filters for the enabled effects. width/height are the frame size at this
    point of the chain; every effect keeps that size."""
    out: List[str] = []
    w, h = max(2, int(width)), max(2, int(height))
    dur = max(0.1, float(duration))
    for key, raw in (effects or {}).items():
        amt = _num(raw, 0, 1)
        if amt <= 0.01 or key not in VIDEO_EFFECTS:
            continue
        if key == "grain":
            out.append(f"noise=alls={4 + amt * 30:.0f}:allf=t")
        elif key == "vhs":
            shift = max(1, round(2 + amt * 8))
            out.append(
                f"rgbashift=rh={shift}:bh=-{shift}:edge=smear,"
                f"noise=alls={6 + amt * 18:.0f}:allf=t,eq=saturation={1 + amt * 0.4:.2f}"
            )
        elif key == "glitch":
            shift = max(2, round(4 + amt * 24))
            # Only every ~0.6s for a few frames, like a data-moshing hiccup.
            out.append(
                f"rgbashift=rh={shift}:gv=-{max(1, shift // 3)}:bh=-{shift}:edge=wrap:"
                f"enable='lt(mod(t\\,0.6)\\,{0.06 + amt * 0.12:.3f})'"
            )
        elif key == "pixelate":
            size = max(2, round(4 + amt * 36))
            out.append(f"pixelize=width={size}:height={size}")
        elif key == "posterize":
            levels = max(2, round(8 - amt * 5))
            step = 256 // levels
            expr = f"trunc(val/{step})*{step}"
            out.append(f"lutrgb=r='{expr}':g='{expr}':b='{expr}'")
        elif key == "sketch":
            out.append(f"edgedetect=low=0.05:high={0.3 - amt * 0.2:.3f}:mode=wires,negate")
        elif key == "edges":
            out.append(f"edgedetect=low=0.08:high=0.25:mode=colormix,eq=saturation={1 + amt * 2:.2f}")
        elif key == "mirror":
            half = max(2, (w // 2) & ~1)
            out.append(
                f"split[mr0][mr1];[mr0]crop={half}:{h}:0:0[mrl];"
                f"[mr1]crop={half}:{h}:0:0,hflip[mrr];[mrl][mrr]hstack,scale={w}:{h}"
            )
        elif key in ("zoomin", "zoomout"):
            z = 0.08 + amt * 0.42
            grow = f"(1+{z:.3f}*t/{dur:.3f})" if key == "zoomin" else f"(1+{z:.3f}*(1-t/{dur:.3f}))"
            out.append(
                f"scale=w='trunc(iw*{grow}/2)*2':h='trunc(ih*{grow}/2)*2':eval=frame,"
                f"crop={w}:{h}"
            )
        elif key == "shake":
            px = max(2, round(4 + amt * 26))
            out.append(
                f"scale={w + 2 * px}:{h + 2 * px},"
                f"crop={w}:{h}:x='{px}+{px}*sin(t*23)*cos(t*7)':y='{px}+{px}*cos(t*19)*sin(t*5)'"
            )
        elif key == "blurbg":
            out.append(
                f"split[sf0][sf1];[sf1]gblur=sigma={3 + amt * 10:.1f}[sf2];"
                f"[sf0][sf2]blend=all_mode=screen:all_opacity={0.25 + amt * 0.35:.2f}"
            )
        elif key == "sharpen":
            out.append(f"unsharp=7:7:{0.6 + amt * 2.0:.2f}")
        elif key == "rainbow":
            out.append(f"hue=H='2*PI*t*{0.1 + amt * 0.6:.3f}':s={1 + amt * 0.5:.2f}")
        elif key == "strobe":
            rate = 2 + amt * 8
            out.append(f"eq=eval=frame:brightness='0.35*gt(sin(2*PI*t*{rate:.2f})\\,0.85)'")
    return out


AUTO_SHOT_RAMP = 0.3        # seconds an Auto Edit framing shot takes to zoom in or out when the project asks for a snap


def zoom_moment_filters(zooms: List[Dict[str, Any]] | None, trim_start: float, width: int, height: int) -> List[str]:
    """Punch-in zooms for chosen moments (CapCut "auto zoom" on emphasis, and the shots Auto Edit's framing plan makes).

    Each zoom is {start, end, amount} in source seconds; amount 0..1 maps to +5%..+45%. By default it eases in and out over
    0.25 s so it does not jump. Optional keys:

      ramp_in / ramp_out   seconds to ease in / out (0.02 .. 3). A hard 0.03 s switch hides behind a jump cut; a long ramp is a slow push.
      fx / fy              where the picture is zoomed *toward*, as a fraction of the frame (the presenter's face; 0.5/0.5 = the middle).

    The zoom is a scale of the whole frame followed by a crop whose offset is `fx` times the extra width, so the point (fx, fy) stays where
    it is while everything grows around it. The anchor is one value for the whole video (the mean of the zooms that give one).
    `t` inside the filter is trim-relative, hence the shift by trim_start.
    """
    terms: List[str] = []
    fxs: List[float] = []
    fys: List[float] = []
    for z in (zooms or [])[:80]:
        try:
            a = float(z.get("start")) - trim_start
            b = float(z.get("end")) - trim_start
        except (TypeError, ValueError, AttributeError):
            continue
        if b - a < 0.1:
            continue
        amt = 0.05 + _num(z.get("amount", 0.5), 0, 1) * 0.4
        both = z.get("ramp")
        r_in = _num(z.get("ramp_in", both if both is not None else 0.25), 0.02, 3.0)
        r_out = _num(z.get("ramp_out", both if both is not None else 0.25), 0.02, 3.0)
        if z.get("kind") == "shot":
            # Framing shots saved by an older Auto Edit snapped in 0.04 s at jump cuts; seen on screen that is a sudden zoom.
            r_in = AUTO_SHOT_RAMP if r_in < 0.1 and a > 0.1 else r_in
            r_out = AUTO_SHOT_RAMP if r_out < 0.1 else r_out
        r_in, r_out = min(r_in, (b - a) / 2), min(r_out, (b - a) / 2)
        # Each ramp is eased (smoothstep: slow, fast, slow), so a zoom starts and lands softly instead of at a constant speed.
        up = f"min(1\\,max(0\\,(t-{a:.3f})/{r_in:.3f}))"
        down = f"min(1\\,max(0\\,({b:.3f}-t)/{r_out:.3f}))"
        ease = lambda k: f"({k}*{k}*(3-2*{k}))"  # noqa: E731
        terms.append(f"{amt:.3f}*{ease(up)}*{ease(down)}")
        if z.get("fx") is not None and z.get("fy") is not None:
            fxs.append(_num(z["fx"], 0, 1))
            fys.append(_num(z["fy"], 0, 1))
    if not terms:
        return []
    w, h = max(2, int(width)), max(2, int(height))
    grow = f"(1+{'+'.join(terms)})"
    fx = sum(fxs) / len(fxs) if fxs else 0.5
    fy = sum(fys) / len(fys) if fys else 0.5
    # crop's in_w is the size the frame had when the graph was built (the scale above changes it per frame), so the offset is
    # written with the same growth expression instead: the extra width is w*(grow-1).
    return [f"scale=w='trunc(iw*{grow}/2)*2':h='trunc(ih*{grow}/2)*2':eval=frame,crop={w}:{h}:x='{fx:.4f}*{w}*({grow}-1)':y='{fy:.4f}*{h}*({grow}-1)'"]


# ─────────────────────────────────────────────────────────────
# Transitions (applied on the final, output-time stream)
# ─────────────────────────────────────────────────────────────
CUT_TRANSITIONS = {
    "none": "Hard cut",
    "dip_black": "Dip to black",
    "flash": "Flash white",
    "zoom": "Zoom punch",
    "blur": "Blur pulse",
}


# Transitions that blend two pictures for real: id -> (name, ffmpeg xfade transition). They need a short overlap of the
# clip before and the clip after the cut, which compose.py takes from the media on either side of it.
BLEND_TRANSITIONS: Dict[str, Tuple[str, str]] = {
    "dissolve": ("Cross dissolve", "fade"),
    "fade_black": ("Fade through black", "fadeblack"),
    "fade_white": ("Fade through white", "fadewhite"),
    "wipe_left": ("Wipe left", "wipeleft"),
    "wipe_right": ("Wipe right", "wiperight"),
    "wipe_up": ("Wipe up", "wipeup"),
    "wipe_down": ("Wipe down", "wipedown"),
    "slide_left": ("Push left", "slideleft"),
    "slide_right": ("Push right", "slideright"),
    "push_up": ("Push up", "slideup"),
    "push_down": ("Push down", "slidedown"),
    "circle_open": ("Circle open", "circleopen"),
    "circle_close": ("Circle close", "circleclose"),
    "radial": ("Clock wipe", "radial"),
    "pixelize": ("Pixelate", "pixelize"),
    "zoom_in": ("Zoom in", "zoomin"),
}


def cut_transition_filters(kind: str, junctions: List[float], width: int, height: int) -> List[str]:
    """Short transitions centred on each cut point (output seconds)."""
    points = [float(p) for p in junctions if p > 0.05][:60]
    if kind not in CUT_TRANSITIONS or kind == "none" or not points:
        return []
    half = 0.18
    # 1 at the junction, 0 at ±half — "tri" is a triangular window.
    tri = "+".join(f"max(0\\,1-abs(t-{p:.3f})/{half})" for p in points)
    if kind == "dip_black":
        return [f"eq=eval=frame:brightness='-0.95*min(1\\,{tri})'"]
    if kind == "flash":
        return [f"eq=eval=frame:brightness='0.9*min(1\\,{tri})':contrast='1-0.5*min(1\\,{tri})'"]
    if kind == "zoom":
        w, h = max(2, width), max(2, height)
        grow = f"(1+0.25*min(1\\,{tri}))"
        return [f"scale=w='trunc(iw*{grow}/2)*2':h='trunc(ih*{grow}/2)*2':eval=frame,crop={w}:{h}"]
    if kind == "blur":
        enable = "+".join(f"between(t\\,{p - half:.3f}\\,{p + half:.3f})" for p in points)
        return [f"gblur=sigma=14:enable='{enable}'"]
    return []


# ─────────────────────────────────────────────────────────────
# Audio FX
# ─────────────────────────────────────────────────────────────
AUDIO_PRESETS: Dict[str, Dict[str, str]] = {
    "none": {"name": "Original", "group": "Basic"},
    "chipmunk": {"name": "Chipmunk", "group": "Voice changer"},
    "helium": {"name": "Helium", "group": "Voice changer"},
    "deep": {"name": "Deep Voice", "group": "Voice changer"},
    "monster": {"name": "Monster", "group": "Voice changer"},
    "robot": {"name": "Robot", "group": "Voice changer"},
    "alien": {"name": "Alien", "group": "Voice changer"},
    "telephone": {"name": "Telephone", "group": "Character"},
    "radio": {"name": "Old Radio", "group": "Character"},
    "megaphone": {"name": "Megaphone", "group": "Character"},
    "underwater": {"name": "Underwater", "group": "Character"},
    "lofi": {"name": "Lo-Fi", "group": "Character"},
    "echo": {"name": "Echo", "group": "Space"},
    "hall": {"name": "Concert Hall", "group": "Space"},
    "room": {"name": "Small Room", "group": "Space"},
    "cave": {"name": "Cave", "group": "Space"},
    "chorus": {"name": "Chorus", "group": "Modulation"},
    "vibrato": {"name": "Vibrato", "group": "Modulation"},
    "tremolo": {"name": "Tremolo", "group": "Modulation"},
    "flanger": {"name": "Flanger", "group": "Modulation"},
    "8d": {"name": "8D Audio", "group": "Modulation"},
    "bassboost": {"name": "Bass Boost", "group": "Tone"},
    "vocal": {"name": "Clear Vocal", "group": "Tone"},
    "warmth": {"name": "Warm", "group": "Tone"},
    "nightcore": {"name": "Nightcore", "group": "Music"},
    "slowed": {"name": "Slowed + Reverb", "group": "Music"},
}


def _pitch(ratio: float, sample_rate: int = 48000) -> str:
    """Pitch shift that keeps the duration (asetrate changes both, atempo undoes the speed)."""
    tempo = 1.0 / ratio
    chain = [f"asetrate={sample_rate}*{ratio:.4f}", f"aresample={sample_rate}"]
    remaining = tempo
    while remaining < 0.5:
        chain.append("atempo=0.5")
        remaining /= 0.5
    while remaining > 2.0:
        chain.append("atempo=2.0")
        remaining /= 2.0
    chain.append(f"atempo={remaining:.5f}")
    return ",".join(chain)


def audio_preset_filters(preset: str | None, sample_rate: int = 48000) -> List[str]:
    """Voice-changer / character presets. All keep the stream length except
    'nightcore' and 'slowed', which change tempo on purpose (music edits)."""
    p = str(preset or "none")
    sr = sample_rate
    table: Dict[str, List[str]] = {
        "chipmunk": [_pitch(1.6, sr)],
        "helium": [_pitch(1.3, sr), "highpass=f=200"],
        "deep": [_pitch(0.72, sr), "bass=g=3"],
        "monster": [_pitch(0.55, sr), "aecho=0.8:0.7:40:0.35", "bass=g=5"],
        "robot": [
            "afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75",
            "aecho=0.8:0.6:8:0.4",
        ],
        "alien": [_pitch(1.25, sr), "vibrato=f=7:d=0.6", "aphaser=type=t:speed=2"],
        "telephone": ["highpass=f=400", "lowpass=f=3200", "acompressor=threshold=0.1:ratio=6", "volume=1.6"],
        "radio": ["highpass=f=500", "lowpass=f=2800", "acrusher=bits=10:mix=0.25", "volume=1.5"],
        "megaphone": ["highpass=f=800", "lowpass=f=3500", "acrusher=bits=8:mix=0.35", "volume=2.2", "alimiter=limit=0.9"],
        "underwater": ["lowpass=f=450", "aecho=0.8:0.8:60:0.5", "vibrato=f=1.5:d=0.3"],
        "lofi": ["lowpass=f=3800", "highpass=f=120", "acrusher=bits=12:mix=0.3", "aecho=0.8:0.4:30:0.2"],
        "echo": ["aecho=0.8:0.88:280:0.45"],
        "hall": ["aecho=0.8:0.85:60|120|240|480:0.35|0.28|0.2|0.12"],
        "room": ["aecho=0.8:0.7:20|45:0.3|0.18"],
        "cave": ["aecho=0.8:0.9:500|1000:0.45|0.3", "lowpass=f=5000"],
        "chorus": ["chorus=0.6:0.9:50|60|40:0.4|0.32|0.3:0.25|0.4|0.3:2|2.3|1.3"],
        "vibrato": ["vibrato=f=6:d=0.5"],
        "tremolo": ["tremolo=f=6:d=0.6"],
        "flanger": ["flanger=delay=2:depth=4:speed=0.4"],
        "8d": ["apulsator=hz=0.125:amount=0.85"],
        "bassboost": ["bass=g=9:f=90", "alimiter=limit=0.95"],
        "vocal": ["highpass=f=90", "equalizer=f=3000:t=q:w=1.2:g=4", "acompressor=threshold=0.08:ratio=3:makeup=2"],
        "warmth": ["bass=g=3:f=200", "treble=g=-3"],
        "nightcore": [f"asetrate={sr}*1.25", f"aresample={sr}"],
        "slowed": [f"asetrate={sr}*0.85", f"aresample={sr}", "aecho=0.8:0.85:60|120|240:0.3|0.22|0.14"],
    }
    return list(table.get(p, []))


def audio_tempo_factor(preset: str | None) -> float:
    """Playback-rate change a preset introduces (1.0 = none)."""
    return {"nightcore": 1.25, "slowed": 0.85}.get(str(preset or "none"), 1.0)


def eq_filters(bass: float = 0.0, mid: float = 0.0, treble: float = 0.0) -> List[str]:
    """3-band EQ in dB (-12..12)."""
    out: List[str] = []
    b, m, t = _num(bass, -15, 15), _num(mid, -15, 15), _num(treble, -15, 15)
    if abs(b) > 0.1:
        out.append(f"bass=g={b:.1f}:f=110")
    if abs(m) > 0.1:
        out.append(f"equalizer=f=1200:t=q:w=0.9:g={m:.1f}")
    if abs(t) > 0.1:
        out.append(f"treble=g={t:.1f}:f=5000")
    return out


def audio_fx_chain(fx: Dict[str, Any] | None, sample_rate: int = 48000) -> List[str]:
    """Full per-stream FX: denoise → preset → EQ → pitch → loudness normalise."""
    fx = fx or {}
    out: List[str] = []
    if fx.get("denoise"):
        out.append("afftdn=nr=14:nf=-40")
    out.extend(audio_preset_filters(fx.get("preset"), sample_rate))
    out.extend(eq_filters(fx.get("bass", 0), fx.get("mid", 0), fx.get("treble", 0)))
    semis = _num(fx.get("pitch", 0), -12, 12)
    if abs(semis) > 0.05:
        out.append(_pitch(2 ** (semis / 12.0), sample_rate))
    if fx.get("normalize"):
        out.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    return out


# ─────────────────────────────────────────────────────────────
# Catalog for the UI
# ─────────────────────────────────────────────────────────────
def catalog() -> Dict[str, Any]:
    return {
        "looks": [{"id": k, "name": v["name"], "group": v["group"], "css": v["css"]} for k, v in LOOKS.items()],
        "video_effects": [{"id": k, **v} for k, v in VIDEO_EFFECTS.items()],
        "transitions": [{"id": k, "name": v} for k, v in CUT_TRANSITIONS.items()] + [{"id": k, "name": v[0], "blend": True} for k, v in BLEND_TRANSITIONS.items()],
        "audio_presets": [{"id": k, **v} for k, v in AUDIO_PRESETS.items()],
    }


def _num(value: Any, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0 if lo <= 0.0 <= hi else lo
    if math.isnan(v):
        return 0.0 if lo <= 0.0 <= hi else lo
    return max(lo, min(hi, v))
