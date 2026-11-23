#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
masks.py — the shapes that hide part of a clip.

A mask is a picture of the same size as the clip's (fitted) frame whose brightness says how much of the clip shows:
white shows it, black hides it, grey in between is the soft edge. The preview in the browser and the export both use the
PNG this module draws, so a mask looks the same in both.

How a shape is drawn, in three steps:
  1. A yes/no picture of where the shape is (a formula for circles, rectangles, lines and bands; a filled outline for the
     heart and the star). Sizes are given in % of the frame, the centre too, and the shape can be turned.
  2. The distance of every pixel from the edge (negative inside, positive outside), from OpenCV's distance transform.
  3. The soft edge: alpha = 0.5 - distance / feather, kept between 0 and 1. A feather of 0 still gets one pixel of
     smoothing, so edges are never jagged.

`invert` swaps what shows and what hides.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import cv2
import numpy as np

SHAPES = ("circle", "rect", "linear", "mirror", "heart", "star")
MAX_SIDE = 4096


def _num(value: Any, default: float, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return max(lo, min(hi, v))


def clean(spec: Dict[str, Any] | None) -> Dict[str, Any]:
    """A mask description with every field present and inside its limits."""
    s = spec or {}
    shape = s.get("shape") if s.get("shape") in SHAPES else "circle"
    return {
        "shape": shape,
        "x": _num(s.get("x"), 50, -100, 200),
        "y": _num(s.get("y"), 50, -100, 200),
        "w": _num(s.get("w"), 60, 1, 400),
        "h": _num(s.get("h"), 60, 1, 400),
        "rotation": _num(s.get("rotation"), 0, -360, 360),
        "feather": _num(s.get("feather"), 6, 0, 100),
        "radius": _num(s.get("radius"), 0, 0, 100),
        "invert": bool(s.get("invert")),
    }


def _outline(shape: str, cx: float, cy: float, rw: float, rh: float, turn: float) -> np.ndarray:
    """Points of a heart or a star, centred on (cx, cy), fitting a box of half-sizes (rw, rh), turned by `turn` radians."""
    if shape == "star":
        pts = []
        for i in range(10):
            r = 1.0 if i % 2 == 0 else 0.4
            a = -math.pi / 2 + i * math.pi / 5
            pts.append((math.cos(a) * r, math.sin(a) * r))
        # a star's points reach about 0.95 down and 1 up; centre it in its box
        pts = [(x, y + 0.025) for x, y in pts]
    else:
        pts = []
        for i in range(160):
            t = i / 160 * 2 * math.pi
            x = 16 * math.sin(t) ** 3
            y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
            pts.append((x / 17.0, (y + 2.6) / 15.5))
    c, s = math.cos(turn), math.sin(turn)
    out = []
    for x, y in pts:
        u, v = x * rw, y * rh
        out.append((cx + u * c - v * s, cy + u * s + v * c))
    return np.array(out, dtype=np.float32)


def _inside(spec: Dict[str, Any], width: int, height: int) -> np.ndarray:
    cx = spec["x"] / 100.0 * width
    cy = spec["y"] / 100.0 * height
    rw = max(0.5, spec["w"] / 100.0 * width / 2.0)
    rh = max(0.5, spec["h"] / 100.0 * height / 2.0)
    turn = math.radians(spec["rotation"])
    shape = spec["shape"]
    if shape in ("heart", "star"):
        canvas = np.zeros((height, width), dtype=np.uint8)
        # Drawn at 4x and brought back down, so the outline is smooth before the distance is measured.
        big = _outline(shape, cx, cy, rw, rh, turn) * 4.0
        small = cv2.resize(cv2.fillPoly(np.zeros((height * 4, width * 4), dtype=np.uint8), [np.round(big).astype(np.int32)], 255), (width, height), interpolation=cv2.INTER_AREA)
        canvas = small
        return canvas >= 128
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = xs + 0.5 - cx
    dy = ys + 0.5 - cy
    c, s = math.cos(-turn), math.sin(-turn)
    u = dx * c - dy * s
    v = dx * s + dy * c
    if shape == "circle":
        return (u / rw) ** 2 + (v / rh) ** 2 <= 1.0
    if shape == "rect":
        r = min(rw, rh) * spec["radius"] / 100.0
        qx = np.abs(u) - rw + r
        qy = np.abs(v) - rh + r
        outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
        return outside <= 0
    if shape == "linear":
        return v <= 0
    return np.abs(v) <= rh  # mirror: a band across the middle


def alpha(spec: Dict[str, Any] | None, width: int, height: int) -> np.ndarray:
    """The mask as an 8-bit picture: 255 shows the clip, 0 hides it."""
    width = int(max(2, min(MAX_SIDE, width)))
    height = int(max(2, min(MAX_SIDE, height)))
    s = clean(spec)
    inside = _inside(s, width, height)
    mask = inside.astype(np.uint8)
    # Signed distance to the edge: positive inside, negative outside, in pixels.
    d_in = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    signed = np.where(inside, d_in - 0.5, -(d_out - 0.5))
    feather = max(1.0, s["feather"] / 100.0 * min(width, height))
    a = np.clip(0.5 + signed / feather, 0.0, 1.0)
    # A feather spreads the edge on both sides of the outline, so the shape keeps its size.
    if s["invert"]:
        a = 1.0 - a
    return np.round(a * 255.0).astype(np.uint8)


def png(spec: Dict[str, Any] | None, width: int, height: int) -> bytes:
    """The mask as a PNG whose ALPHA channel is the mask (white where it shows), for the browser's CSS mask and for ffmpeg."""
    a = alpha(spec, width, height)
    rgba = np.dstack([np.full_like(a, 255), np.full_like(a, 255), np.full_like(a, 255), a])
    ok, data = cv2.imencode(".png", rgba)
    if not ok:
        raise RuntimeError("could not draw the mask")
    return data.tobytes()


def fitted_size(src_w: int, src_h: int, frame_w: int, frame_h: int) -> Tuple[int, int]:
    """Size of a picture of src_w x src_h shrunk (or grown) to fit inside the frame, both sides even. The export and the mask use this one rule."""
    s = min(frame_w / max(1, src_w), frame_h / max(1, src_h))
    w = max(2, int(round(src_w * s / 2.0)) * 2)
    h = max(2, int(round(src_h * s / 2.0)) * 2)
    return min(w, frame_w + (frame_w % 2)), min(h, frame_h + (frame_h % 2))
