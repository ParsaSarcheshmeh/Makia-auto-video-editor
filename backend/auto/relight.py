"""Relight: change how the presenter is lit, after the recording.

A photo is light times surface. Without knowing the surface, light cannot be moved; so the first thing made here is a rough
idea of the presenter's shape, and everything else is ordinary lighting arithmetic on top of it.

    the shape     `shape()`: the cut-out of the presenter (the matte BG Replace already makes) is "inflated" like a balloon:
                  far from the outline is near the camera, the outline itself curves away. To that, a little relief from the
                  picture's own smoothed brightness is added (a nose and cheeks catch more light than eye sockets). The slope of
                  this height map gives every pixel a direction it faces (a normal). It is a guess, but a smooth and steady one,
                  and for soft studio-style light that is what matters.
    a key light   from any side and height, any colour: each pixel is brightened by how squarely it faces the light and dimmed
                  a little where it faces away, so the light has a direction instead of only making everything brighter.
    a rim light   a coloured edge from behind, on the side away from the key: what separates a person from a background.
    shadow fill   harsh shadows are evened out: the picture's large-scale light and dark (its illumination, found with an
                  edge-keeping blur) is compressed while the fine detail riding on it is left alone, which lifts a dark side of
                  a face without washing the face out.
    exposure, warmth, background level   plain gains.

`auto()` chooses the settings by measuring a few frames: how bright the face is, how uneven its two sides are, whether the
whites lean blue or orange, and, when a new background is used, where that background's light comes from and what colour it is,
so the presenter looks lit by the room they are put in. Every number it picks is returned with the reason, and all of them are
ordinary settings the user can then change.

Lighting is low in detail, so the shape and the light are worked out on a quarter-size picture and stretched back: about a
hundredth of a second a frame on top of the cut-out.

    light = clean({"key": 0.5, "azimuth": -40, "height": 30})     # anything missing is neutral
    lit = apply(frame, keep, light)                               # frame uint8 BGR, keep float 0..1
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Every setting with its neutral value and its limits. Neutral everywhere means the picture is returned untouched.
SETTINGS: Dict[str, Tuple[float, float, float]] = {
    "exposure": (0.0, -1.0, 1.0),       # stops: +1 doubles the light on the presenter
    "warmth": (0.0, -1.0, 1.0),         # -1 cooler (blue), +1 warmer (orange)
    "shadows": (0.0, 0.0, 1.0),         # how much harsh shadow on the presenter is evened out
    "key": (0.0, 0.0, 1.5),             # strength of the key light
    "azimuth": (0.0, -180.0, 180.0),    # where the key comes from: 0 the camera, -90 the left of the picture, 90 the right, 180 behind
    "height": (25.0, -60.0, 85.0),      # degrees above (or below) eye level
    "rim": (0.0, 0.0, 1.5),             # strength of the edge light from behind
    "background": (0.0, -1.0, 1.0),     # darker or brighter background (everything that is not the presenter)
}
COLOURS = {"key_colour": "#FFFFFF", "rim_colour": "#FFFFFF"}
FACE_TARGET = 128.0         # the brightness (0..255) the middle of a well exposed face sits around (glasses, brows and shade included)


def clean(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Settings from anywhere (the browser, a saved job) as a complete, safe set: every number inside its limits, every colour a
    proper #RRGGBB, unknown names dropped."""
    raw = raw if isinstance(raw, dict) else {}
    out: Dict[str, Any] = {}
    for name, (neutral, lo, hi) in SETTINGS.items():
        try:
            v = float(raw.get(name, neutral))
        except (TypeError, ValueError):
            v = neutral
        out[name] = round(min(hi, max(lo, v if math.isfinite(v) else neutral)), 3)
    for name, neutral in COLOURS.items():
        c = str(raw.get(name, neutral)).strip().lstrip("#")
        out[name] = "#" + c.upper() if len(c) == 6 and all(ch in "0123456789abcdefABCDEF" for ch in c) else neutral
    return out


def is_neutral(light: Dict[str, Any]) -> bool:
    """Would these settings change nothing?"""
    return all(abs(float(light.get(k, 0.0))) < 1e-3 for k in ("exposure", "warmth", "shadows", "key", "rim", "background"))


def _bgr(colour: str) -> np.ndarray:
    """#RRGGBB as blue, green, red with its strongest channel at 1: a colour of light, not a brightness."""
    c = colour.lstrip("#")
    rgb = np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)
    return (rgb / max(1.0, float(rgb.max())))[::-1].copy()


def direction(azimuth: float, height: float) -> np.ndarray:
    """The unit vector pointing from the presenter toward a light: x to the right of the picture, y down, z toward the camera."""
    a, e = math.radians(azimuth), math.radians(height)
    return np.array([math.sin(a) * math.cos(e), -math.sin(e), math.cos(a) * math.cos(e)], np.float32)


def shape(keep: np.ndarray, grey: np.ndarray) -> np.ndarray:
    """The direction every pixel of the presenter faces (H x W x 3 unit vectors, see `direction` for the axes).

    `keep` is the cut-out (0..1) and `grey` the picture's brightness (0..1), both at the small working size. The cut-out is
    inflated into a dome (height = a quarter circle over the distance to the outline, up to an eighth of the picture's width),
    the smoothed brightness adds a fifth as much relief, and the slope of the sum is the normal."""
    import cv2

    h, w = keep.shape
    inside = (keep > 0.5).astype(np.uint8)
    # The picture's own border is not an outline: a body that runs off the bottom of the frame keeps curving only at its sides.
    padded = cv2.copyMakeBorder(inside, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    reach = max(4.0, w / 8.0)
    t = np.clip(dist / reach, 0.0, 1.0)
    dome = np.sqrt(1.0 - (1.0 - t) ** 2) * reach
    relief = cv2.GaussianBlur(grey, (0, 0), max(1.5, w / 90.0)) * reach * 0.2
    height = cv2.GaussianBlur((dome + relief).astype(np.float32), (0, 0), max(1.0, w / 120.0))
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    n = np.dstack([-gx, -gy, np.ones_like(gx)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def _illumination(grey: np.ndarray) -> np.ndarray:
    """The picture's large-scale light and dark, with edges kept: a guided filter of the brightness by itself over a wide window.
    (A plain blur would spill a bright wall onto the edge of a dark shoulder and leave a halo when shadows are lifted.)"""
    import cv2

    r = max(4, grey.shape[1] // 14)
    box = lambda a: cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1))  # noqa: E731
    mean = box(grey)
    var = box(grey * grey) - mean * mean
    a = var / (var + 0.01)
    return np.clip(box(a) * grey + box(mean - a * mean), 0.02, 1.0)


def gains(frame: np.ndarray, keep: np.ndarray, light: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """What the light does, at a quarter of the frame's size: `(gain, add)`, each H/4 x W/4 x 3 float32, to be used as
    `frame * gain + add`. Kept apart from `apply` so the amounts can be looked at (and tested) on their own."""
    import cv2

    h, w = frame.shape[:2]
    size = (max(8, w // 4), max(8, h // 4))
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    k = cv2.resize(keep, size, interpolation=cv2.INTER_AREA)
    grey = small @ np.array([0.114, 0.587, 0.299], np.float32)
    gain = np.ones((size[1], size[0], 3), np.float32)
    add = np.zeros_like(gain)
    on = k[..., None]
    # Brightening is held back where the picture is already bright (fully from about nine tenths of white): a face is lifted, a white
    # blouse beside it is not pushed into plain white.
    room_up = (1.0 - np.clip((grey - 0.6) / 0.32, 0.0, 1.0) ** 1.5)[..., None]

    if light["shadows"] > 1e-3:
        lit = _illumination(grey)
        lift = np.clip(lit ** (-0.55 * light["shadows"]), 1.0, 2.6)        # dark illumination is raised, bright left alone
        lift /= max(1.0, float(np.percentile(lift[k > 0.5], 20)) if (k > 0.5).any() else 1.0)   # what was well lit stays as bright as it was
        gain *= 1.0 + (np.clip(lift, 1.0, 2.6)[..., None] - 1.0) * on * room_up
    if light["key"] > 1e-3 or light["rim"] > 1e-3:
        normals = shape(k, grey)
        to_key = direction(light["azimuth"], light["height"])
        if light["key"] > 1e-3:
            facing = np.clip(normals @ to_key, 0.0, 1.0)[..., None]
            lit = (1.0 - 0.45 * light["key"]) + 1.1 * light["key"] * facing * _bgr(light["key_colour"])
            gain *= 1.0 + (lit - 1.0) * on
        if light["rim"] > 1e-3:
            behind = direction(light["azimuth"] + 180.0, 20.0)       # straight through the presenter from the key: the far side's edge catches it
            grazing = (1.0 - np.clip(normals[..., 2], 0.0, 1.0)) ** 2 * np.clip(normals @ behind + 0.35, 0.0, 1.0)
            add += (0.55 * light["rim"] * grazing * k)[..., None] * _bgr(light["rim_colour"])
    if abs(light["exposure"]) > 1e-3:
        gain *= 1.0 + (2.0 ** light["exposure"] - 1.0) * on * (room_up if light["exposure"] > 0 else 1.0)
    if abs(light["warmth"]) > 1e-3:
        tint = np.array([1.0 - 0.14 * light["warmth"], 1.0, 1.0 + 0.14 * light["warmth"]], np.float32)       # blue, green, red
        gain *= 1.0 + (tint - 1.0) * on
    if abs(light["background"]) > 1e-3:
        gain *= 1.0 + (2.0 ** (0.9 * light["background"]) - 1.0) * (1.0 - on)
    return gain, add


def apply(frame: np.ndarray, keep: np.ndarray, light: Dict[str, Any]) -> np.ndarray:
    """The frame relit (uint8, same size). `keep` says where the presenter is (float 0..1, frame-sized); `light` comes from
    `clean()`. Highlights are rolled off instead of clipped, so a brightened white blouse keeps its folds."""
    import cv2

    if is_neutral(light):
        return frame
    h, w = frame.shape[:2]
    gain, add = gains(frame, keep, light)
    gain = cv2.resize(gain, (w, h), interpolation=cv2.INTER_LINEAR)
    from . import fastpix

    if fastpix.READY:       # the same arithmetic in one walk over the frame (fastpix.py)
        added = float(add.max()) > 1e-4
        return fastpix.light(frame, gain, cv2.resize(add, (w, h), interpolation=cv2.INTER_LINEAR) if added else gain, added)
    src = frame.astype(np.float32)
    out = src * gain
    # Multiplying a colour makes it brighter AND more colourful by the same factor: a scarf lifted by a third comes out a third
    # louder, which reads as "too colourful", not as "better lit". So where the light brightens, the colour is let grow only
    # half as far as the brightness (in stops); where it darkens, colour is left to fall with it, as it does in a real shadow.
    weights = np.array([0.114, 0.587, 0.299], np.float32)
    before, after = src @ weights, out @ weights
    lift = np.maximum(after / np.maximum(before, 1.0), 1.0)
    grey = after[..., None]
    out = grey + (out - grey) / np.sqrt(lift)[..., None]
    if float(add.max()) > 1e-4:
        out += cv2.resize(add, (w, h), interpolation=cv2.INTER_LINEAR) * 255.0
    over = out > 200.0
    if over.any():      # above 200 the rest of the way to white is taken ever more slowly: 255 is approached, never passed
        out[over] = 200.0 + 55.0 * (1.0 - np.exp(-(out[over] - 200.0) / 55.0))
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def measure(frames: List[np.ndarray], keeps: List[np.ndarray], faces: List[Optional[Tuple[float, float, float]]]) -> Dict[str, float]:
    """What `auto()` looks at, over a few frames: `{face, left, right, harsh, cast}`.

        face         median brightness of the face (0..255)
        left/right   the same for its two halves (a big difference is light from one side only)
        harsh        how far the face's darkest tenth is below its middle (0..1)
        cast         how far the picture's near-whites lean orange (+) or blue (-), as red/blue - 1

    `faces` gives each frame's face as (centre x, centre y, radius) in 0..1 of the frame, or None; without one the top third of
    the cut-out's bounding box stands in for it."""
    face, left, right, harsh, cast = [], [], [], [], []
    for frame, keep, spot in zip(frames, keeps, faces):
        h, w = frame.shape[:2]
        grey = frame.astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)
        ys, xs = np.where(keep > 0.6)
        if ys.size < 50:
            continue
        if spot:
            cx, cy, r = spot[0] * w, spot[1] * h, max(8.0, spot[2] * w)
        else:
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            cx, cy, r = (x0 + x1) / 2, y0 + (y1 - y0) * 0.17, max(8.0, (x1 - x0) * 0.16)
        yy, xx = np.ogrid[:h, :w]
        disc = ((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r) & (keep > 0.6)
        if disc.sum() < 30:
            continue
        vals = grey[disc]
        mid = float(np.median(vals))
        face.append(mid)
        l, rt = grey[disc & (xx < cx)], grey[disc & (xx >= cx)]
        if l.size > 10 and rt.size > 10:
            left.append(float(np.median(l)))
            right.append(float(np.median(rt)))
        harsh.append(max(0.0, (mid - float(np.percentile(vals, 10))) / max(1.0, mid)))
        flat = frame.reshape(-1, 3).astype(np.float32)
        top = flat[grey.reshape(-1) >= np.percentile(grey, 92)]
        pale = top[(top.max(axis=1) - top.min(axis=1)) < 45]
        if pale.shape[0] > 50:
            cast.append(float(pale[:, 2].mean() / max(1.0, pale[:, 0].mean()) - 1.0))
    med = lambda v, d: float(np.median(v)) if v else d  # noqa: E731
    return {"face": med(face, FACE_TARGET), "left": med(left, 0.0), "right": med(right, 0.0), "harsh": med(harsh, 0.0), "cast": med(cast, 0.0)}


def tame(light: Dict[str, Any], frames: List[np.ndarray], keeps: List[np.ndarray]) -> Tuple[Dict[str, Any], float]:
    """An automatic light held to what these frames can take: `(light, share kept)`.

    The light is tried on the frames it was measured from (at a small size). If the presenter comes out more than an eighth
    brighter on average, or noticeably more of them ends up near white than before (a white blouse losing its folds), every
    brightening setting is turned down by a quarter and it is tried again. What `auto` asks for is an intention; this is the check
    that the picture actually looks like it."""
    import cv2

    weights = np.array([0.114, 0.587, 0.299], np.float32)
    small = []
    for frame, keep in zip(frames, keeps):
        h, w = frame.shape[:2]
        k = 320.0 / max(h, w)
        size = (max(16, round(w * k)), max(16, round(h * k)))
        small.append((cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.resize(keep, size, interpolation=cv2.INTER_AREA)))
    light, kept = dict(light), 1.0
    for _ in range(8):
        worst_gain, worst_white = 1.0, 0.0
        for frame, keep in small:
            on = keep > 0.6
            if on.sum() < 50:
                continue
            a, b = (frame.astype(np.float32) @ weights)[on], (apply(frame, keep, light).astype(np.float32) @ weights)[on]
            worst_gain = max(worst_gain, float(b.mean()) / max(1.0, float(a.mean())))
            worst_white = max(worst_white, float((b > 238).mean()) - float((a > 238).mean()))
        if worst_gain <= 1.12 and worst_white <= 0.02:
            break
        for name in ("exposure", "shadows", "key", "rim"):
            light[name] = round(max(0.0, float(light[name])) * 0.75, 3) if name != "exposure" or light[name] > 0 else light[name]
        kept *= 0.75
    return clean(light), kept


def room_light(background: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    """Where the light of a background picture seems to come from and what colour it is: `{azimuth, colour, level}`.

    Its brighter half (left or right) is taken as the side the light is on, the colour is that of its brightest fifth, and
    `level` its overall brightness 0..1. None without a background."""
    if background is None:
        return None
    b = background.astype(np.float32)
    grey = b @ np.array([0.114, 0.587, 0.299], np.float32)
    w = grey.shape[1]
    lean = (float(grey[:, w // 2:].mean()) - float(grey[:, :w // 2].mean())) / max(1.0, float(grey.mean()))
    bright = b.reshape(-1, 3)[grey.reshape(-1) >= np.percentile(grey, 80)].mean(axis=0)
    bright = bright / max(1.0, float(bright.max()))
    colour = "#%02X%02X%02X" % tuple(int(round(255 * (0.8 + 0.2 * c))) for c in bright[::-1])     # held near white: a hint of the room, not a wash
    return {"azimuth": float(np.clip(lean * 220.0, -60.0, 60.0)), "colour": colour, "level": float(grey.mean() / 255.0)}


def auto(seen: Dict[str, float], room: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], List[str]]:
    """Settings for "just make the light better", from what `measure` found (and the new background, when there is one), with
    the reasons in plain words. Each choice is modest on purpose: it runs unseen on a whole video."""
    light: Dict[str, Any] = {}
    why: List[str] = []
    stops = math.log2(FACE_TARGET / max(20.0, seen["face"]))
    if abs(stops) > 0.2:
        light["exposure"] = float(np.clip(stops * 0.5, -0.5, 0.35))
        why.append(f"The face reads {seen['face']:.0f} of 255; it is {'brightened' if stops > 0 else 'brought down'} toward {FACE_TARGET:.0f}.")
    if seen["harsh"] > 0.22:
        light["shadows"] = float(np.clip((seen["harsh"] - 0.15) * 0.8, 0.1, 0.3))
        why.append("Shadows on the face are deep, so they are evened out.")
        if light.get("exposure", 0.0) > 0:          # lifting the shadows already brightens the face: the two together would overdo it
            light["exposure"] = round(light["exposure"] * 0.55, 3)
    if abs(seen["cast"]) > 0.05:
        light["warmth"] = float(np.clip(-seen["cast"] * 0.8, -0.3, 0.3))
        why.append(f"White things lean {'orange' if seen['cast'] > 0 else 'blue'}; the colour is corrected.")
    uneven = (seen["right"] - seen["left"]) / max(1.0, (seen["right"] + seen["left"]) / 2) if seen["left"] and seen["right"] else 0.0
    if room:
        light.update(key=0.18, azimuth=room["azimuth"] if abs(room["azimuth"]) > 8 else -30.0, height=30.0, key_colour=room["colour"], rim=0.1, rim_colour=room["colour"])
        why.append("The key light comes from the bright side of the new background and takes a little of its colour, so you look lit by that room.")
    elif abs(uneven) > 0.14:
        side = -55.0 if uneven > 0 else 55.0          # light the darker side
        light.update(key=float(np.clip(abs(uneven) * 1.0, 0.15, 0.4)), azimuth=side, height=25.0)
        why.append(f"The {'left' if uneven > 0 else 'right'} side of the face is darker, so a soft light is added from that side.")
    else:
        light.update(key=0.15, azimuth=-35.0, height=30.0, rim=0.1)
        why.append("The light is even but flat: a gentle key from the upper left and a thin edge light add shape.")
    return clean(light), why
