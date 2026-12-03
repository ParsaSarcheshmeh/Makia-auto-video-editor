#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compose.py — put the video tracks together.

The studio's video is a list of clips in TIMELINE seconds. Track 0 is the main track: pieces of video files, pictures and
held frames laid one after another (gaps allowed). Tracks 1 and up are stacked above it and may overlap it freely. Every clip
has its own speed (a steady rate or a ramp), direction, volume, fades, position/size/turn/opacity in the frame (each of them
can move over time with keyframes), a mask, a blend mode and filters.

`compose_main` renders all of that into ONE intermediate file whose clock is the timeline: second 0 is the first frame, the
last second is the end of the last clip on any track. Everything else (pictures, titles, subtitles, music, zooms, filters for
a stretch, the look of the whole video, the canvas, the output format) is then applied to that file by `editor.export_edit`,
exactly as it was applied to a single source video before, so none of that code needs to know about clips.

A project whose main track is one untouched clip and nothing else skips this step (`is_plain`).

How a clip becomes a picture, in order:
  1. Its media is cut into pieces (one piece, or sixteen for a speed ramp), each played at a steady speed, then joined.
  2. The clip's filters and look are applied, and the picture is fitted to the frame.
  3. If it is masked, moved over time, turned, faded or on an upper track, it is made into a picture with transparency:
     the mask and opacity become the transparency, then it is scaled, turned and placed.
  4. Fades at its ends.
Then the main track is joined (with real blending transitions where a cut has one), and each upper-track clip is laid over
it (plainly, or with a blend mode) during its own seconds. The sound of every clip is mixed.

The same arithmetic for ramps and keyframes lives in frontend/src/lib/motion.ts; backend/test_timeline.py and
frontend/tests/motion.test.ts check the same numbers on both sides.
"""
from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import masks
import hwenc
from effects import BLEND_TRANSITIONS, adjust_filters, cut_transition_filters, look_filters
from editor import SAMPLE_RATE, _atempo_chain, _basic_look_filters, _clamp, _even, opening, picture_lead, probe_media
from enhancer import PROGRESS_RE, _available_encoders, _time_to_seconds

MIN_LEN = 0.04
MAX_CLIPS = 400
MAX_TRACK = 4
CURVE_CHUNKS = 16
MIN_RATE = 0.1
MAX_RATE = 16.0

# Our blend names -> ffmpeg's. The picture underneath is the first input, the clip the second (as in Photoshop).
BLEND_MODES = {
    "multiply": "multiply", "screen": "screen", "overlay": "overlay", "darken": "darken", "lighten": "lighten", "dodge": "dodge", "burn": "burn",
    "softlight": "softlight", "hardlight": "hardlight", "difference": "difference", "exclusion": "exclusion", "add": "addition",
}
# The colour that changes nothing under each mode, so the part of the frame the clip does not cover is left alone.
NEUTRAL = {"multiply": "white", "darken": "white", "burn": "white", "overlay": "0x808080", "softlight": "0x808080", "hardlight": "0x808080"}

TILT_AXES = ("tiltX", "tiltY")
TILT_LIMIT = 45
ANIMATED = ("x", "y", "scale", "rotation", "opacity", *TILT_AXES)


# ───────────────────────── lengths, speed ramps, keyframes ─────────────────────────
def track_of(c: Dict[str, Any]) -> int:
    try:
        return int(max(0, min(MAX_TRACK, int(c.get("track") or 0))))
    except (TypeError, ValueError):
        return 0


def curve_at(points: Optional[List[Dict[str, Any]]], at: float) -> float:
    """The ramp's speed multiplier at progress `at` (0 to 1): straight lines between points, flat beyond the first and last."""
    if not points:
        return 1.0
    p = sorted(({"at": float(q.get("at", 0)), "speed": float(q.get("speed", 1))} for q in points), key=lambda q: q["at"])
    if at <= p[0]["at"]:
        return p[0]["speed"]
    if at >= p[-1]["at"]:
        return p[-1]["speed"]
    i = 0
    while i < len(p) - 2 and at >= p[i + 1]["at"]:
        i += 1
    a, b = p[i], p[i + 1]
    span = b["at"] - a["at"]
    return a["speed"] + (b["speed"] - a["speed"]) * ((at - a["at"]) / span if span > 1e-9 else 1.0)


def chunks_of(c: Dict[str, Any]) -> List[Dict[str, float]]:
    """The steady-speed slices a clip plays, in playing order. One slice without a ramp (or for a picture), sixteen with one."""
    src_in, src_out = float(c.get("src_in", 0)), float(c.get("src_out", 0))
    span = max(0.0, src_out - src_in)
    kind = c.get("kind", "video")
    curve = c.get("curve") or []
    if kind != "video" or not curve:
        speed = _clamp(c.get("speed", 1.0), 0.05, 16.0) if kind == "video" else 1.0
        return [{"lo": src_in, "hi": src_out, "speed": speed, "length": span / speed, "offset": 0.0}]
    n = CURVE_CHUNKS
    m = span / n
    out: List[Dict[str, float]] = []
    offset = 0.0
    for k in range(n):
        speed = _clamp(_clamp(c.get("speed", 1.0), 0.05, 16.0) * curve_at(curve, (k + 0.5) / n), MIN_RATE, MAX_RATE)
        lo = src_out - (k + 1) * m if c.get("reverse") else src_in + k * m
        length = m / speed
        out.append({"lo": lo, "hi": lo + m, "speed": speed, "length": length, "offset": offset})
        offset += length
    return out


def clip_length(c: Dict[str, Any]) -> float:
    """Seconds a clip lasts on the timeline."""
    if c.get("kind", "video") == "video":
        if c.get("curve"):
            return sum(k["length"] for k in chunks_of(c))
        return max(0.0, float(c.get("src_out", 0)) - float(c.get("src_in", 0))) / _clamp(c.get("speed", 1.0), 0.1, 16.0)
    return max(0.0, float(c.get("src_out", 0)) - float(c.get("src_in", 0)))


def ease_expr(kind: str, u: str) -> str:
    """ffmpeg expression for an ease applied to `u` (0 to 1)."""
    if kind == "in":
        return f"({u})*({u})"
    if kind == "out":
        return f"(1-(1-({u}))*(1-({u})))"
    if kind == "inout":
        return f"(({u})*({u})*(3-2*({u})))"
    if kind == "hold":
        return "0"
    return f"({u})"


def key_points(c: Dict[str, Any], prop: str) -> List[Tuple[float, float, str]]:
    raw = (c.get("keyframes") or {}).get(prop) or []
    pts = sorted(((float(k.get("t", 0)), float(k.get("v", 0)), str(k.get("ease", "linear"))) for k in raw), key=lambda k: k[0])
    return pts


def value_at(points: List[Tuple[float, float, str]], t: float, base: float) -> float:
    """Python twin of motion.ts `valueAt`, used by tests and by the checks in this module."""
    if not points:
        return base
    if t <= points[0][0]:
        return points[0][1]
    if t >= points[-1][0]:
        return points[-1][1]
    i = 0
    while i < len(points) - 2 and t >= points[i + 1][0]:
        i += 1
    (ta, va, ea), (tb, vb, _) = points[i], points[i + 1]
    u = (t - ta) / (tb - ta) if tb - ta > 1e-9 else 1.0
    e = {"in": u * u, "out": 1 - (1 - u) * (1 - u), "inout": u * u * (3 - 2 * u), "hold": 0.0}.get(ea, u)
    return va + (vb - va) * e


def kf_expr(points: List[Tuple[float, float, str]], base: float, time_var: str) -> str:
    """An ffmpeg expression for a keyframed value, in terms of `time_var` (an expression for seconds from the clip's start)."""
    if not points:
        return f"{base:.5f}"
    if len(points) == 1:
        return f"{points[0][1]:.5f}"
    tv = f"({time_var})"
    expr = f"{points[-1][1]:.5f}"
    for i in range(len(points) - 2, -1, -1):
        (ta, va, ea), (tb, vb, _) = points[i], points[i + 1]
        span = max(1e-6, tb - ta)
        u = f"({tv}-{ta:.5f})/{span:.5f}"
        seg = f"({va:.5f}+({vb - va:.5f})*{ease_expr(ea, u)})"
        expr = f"if(lt({tv},{tb:.5f}),{seg},{expr})"
    return f"if(lt({tv},{points[0][0]:.5f}),{points[0][1]:.5f},{expr})"


def is_animated(c: Dict[str, Any]) -> bool:
    return any(len((c.get("keyframes") or {}).get(p) or []) > 0 for p in ANIMATED)


def is_still(c: Dict[str, Any]) -> bool:
    """A clip whose transform is the plain, centred, full-frame one and does nothing else to the picture."""
    t = c.get("transform") or {}
    return (
        abs(float(t.get("scale", 1)) - 1) < 1e-6 and abs(float(t.get("rotation", 0))) < 1e-6 and abs(float(t.get("opacity", 1)) - 1) < 1e-6
        and abs(float(t.get("x", 50)) - 50) < 1e-6 and abs(float(t.get("y", 50)) - 50) < 1e-6 and not c.get("mask") and not is_animated(c)
        and not any(t.get(axis, 0) for axis in TILT_AXES)
    )


# ───────────────────────── tracks ─────────────────────────
def _non_overlapping(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = sorted((c for c in items if clip_length(c) >= MIN_LEN), key=lambda c: float(c.get("start", 0)))
    cursor = 0.0
    out: List[Dict[str, Any]] = []
    for c in ordered:
        start = max(float(c.get("start", 0)), cursor)
        out.append({**c, "start": start})
        cursor = start + clip_length(c)
    return out


def normalize(clips: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The main track's clips, sorted, and never overlapping (a clip that would start before the previous one ends starts when it ends)."""
    return _non_overlapping([c for c in clips if track_of(c) == 0])[:MAX_CLIPS]


def layers_of(clips: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Clips on the tracks above the main one, back to front (a higher track is in front), each track free of overlaps."""
    out: List[Dict[str, Any]] = []
    for n in range(1, MAX_TRACK + 1):
        out += [{**c, "track": n} for c in _non_overlapping([c for c in clips if track_of(c) == n])]
    return out[:MAX_CLIPS]


def total_seconds(clips: List[Dict[str, Any]]) -> float:
    return max((float(c["start"]) + clip_length(c) for c in normalize(clips) + layers_of(clips)), default=0.0)


def is_plain(clips: List[Dict[str, Any]]) -> bool:
    """One video clip from the start of its file, played normally and unchanged, with nothing above it: the file itself is the main track."""
    if layers_of(clips):
        return False
    live = normalize(clips)
    if len(live) != 1:
        return False
    c = live[0]
    t = c.get("transform") or {}
    return (
        c.get("kind", "video") == "video" and float(c["start"]) < 0.01 and float(c.get("src_in", 0)) < 0.01 and abs(float(c.get("speed", 1)) - 1) < 1e-6
        and not c.get("reverse") and abs(float(c.get("volume", 1)) - 1) < 1e-6 and not c.get("muted") and not c.get("fade_in") and not c.get("fade_out")
        and not (c.get("filters") or {}) and c.get("look", "none") in ("none", None, "") and not (c.get("adjust") or {}) and not c.get("curve")
        and not t.get("hflip") and not t.get("vflip") and is_still(c)
    )


SEAM_FADE = 0.008   # seconds of sound dipped on each side of a cut between two main-track clips


# ───────────────────────── building the ffmpeg command ─────────────────────────
class _Graph:
    """The growing ffmpeg command: input arguments in order, and the filter graph that connects them."""

    def __init__(self, scratch: Path) -> None:
        self.scratch = scratch
        self.inputs: List[str] = []
        self.count = 0
        self.parts: List[str] = []
        self.uid = 0
        self.temp_files: List[Path] = []

    def add_input(self, *args: str) -> int:
        self.inputs += list(args)
        self.count += 1
        return self.count - 1

    def label(self, hint: str) -> str:
        self.uid += 1
        return f"{hint}{self.uid}"

    def add(self, text: str) -> None:
        self.parts.append(text)


def _fit_size(info: Dict[str, Any], width: int, height: int) -> Tuple[int, int]:
    return masks.fitted_size(int(info.get("width") or width), int(info.get("height") or height), width, height)


def _silence(g: _Graph, seconds: float, label: str) -> None:
    g.add(f"anullsrc=r={SAMPLE_RATE}:cl=stereo,atrim=duration={max(0.0, seconds):.4f},asetpts=PTS-STARTPTS[{label}]")


def _pieces(c: Dict[str, Any], head: float, tail: float, duration: float) -> Tuple[List[Dict[str, float]], float, float]:
    """The media pieces to play for a video clip, plus how much of the extra seconds at the head/tail the file could not supply.

    The extra seconds exist only for blending transitions: a clip that is cross-dissolved into its neighbour needs a little
    more picture on that side of the cut. They come from the file when it has that media (forward clips at a steady speed),
    and are otherwise filled by holding the first or last picture.
    """
    chunks = chunks_of(c)
    pieces = [{"lo": k["lo"], "hi": k["hi"], "speed": k["speed"], "reverse": bool(c.get("reverse"))} for k in chunks]
    short_head, short_tail = head, tail
    if not c.get("curve") and not c.get("reverse"):
        speed = pieces[0]["speed"]
        lo, hi = pieces[0]["lo"], pieces[0]["hi"]
        if head > 0:
            take = min(head * speed, lo)
            if take > 0.02:
                pieces.insert(0, {"lo": lo - take, "hi": lo, "speed": speed, "reverse": False})
                short_head = head - take / speed
        if tail > 0:
            room = max(0.0, duration - hi) if duration > 0 else 0.0
            take = min(tail * speed, room)
            if take > 0.02:
                pieces.append({"lo": hi, "hi": hi + take, "speed": speed, "reverse": False})
                short_tail = tail - take / speed
    return pieces, max(0.0, short_head), max(0.0, short_tail)


def _perspective_filters(c: Dict[str, Any], fps: float, head: float) -> List[str]:
    """Project a clip around its centre, keeping transparent pixels outside the projected quad."""
    transform = c.get("transform") or {}
    points = [key_points(c, axis) for axis in TILT_AXES]
    bases = [_clamp(transform.get(axis, 0), -TILT_LIMIT, TILT_LIMIT) for axis in TILT_AXES]
    if not any(points) and not any(bases):
        return []
    # FFmpeg counts input frames from one. The transition's lead-in precedes clip-local time zero.
    clock = f"((in-1)/{fps:.8f}-{head:.8f})"
    ax, ay = [f"({kf_expr([(t, _clamp(v, -TILT_LIMIT, TILT_LIMIT), ease) for t, v, ease in keys], base, clock)})*PI/180"
              for keys, base in zip(points, bases)]
    distance = "(2*max(W-4,H-4))"
    corners = []
    for n, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        x, y = f"({sx}*W/2)", f"({sy}*H/2)"
        depth = f"(-{x}*sin({ay})+{y}*sin({ax})*cos({ay}))"
        zoom = f"({distance}/({distance}-{depth}))"
        corners.extend((f"x{n}='W/2+({x}*cos({ay})+{y}*sin({ax})*sin({ay}))*{zoom}'",
                        f"y{n}='H/2+{y}*cos({ax})*{zoom}'"))
    # Perspective extends boundary pixels, so give it a transparent border and crop back to the input size.
    return ["format=yuva444p", "pad=iw+4:ih+4:2:2:color=black@0",
            "perspective=sense=destination:eval=frame:" + ":".join(corners),
            "crop=iw-4:ih-4:2:2", "format=rgba"]


def _transform_stage(g: _Graph, c: Dict[str, Any], src: str, fw: int, fh: int, fps: float, stream_len: float, head: float) -> str:
    """Mask, opacity, size and turn. Returns the label of a picture with transparency (placing it is the overlay's job)."""
    t = c.get("transform") or {}
    ct = f"t-{head:.5f}" if head else "t"  # seconds from the clip's start, inside this stream (geq calls the time T)
    ct_geq = ct.replace("t", "T", 1)
    kx, ky, ks, kr, ko = (key_points(c, p) for p in ("x", "y", "scale", "rotation", "opacity"))
    base_scale = _clamp(t.get("scale", 1.0), 0.05, 8.0)
    base_rot = _clamp(t.get("rotation", 0.0), -360, 360)
    base_op = _clamp(t.get("opacity", 1.0), 0.0, 1.0)
    cur = src
    g.add(f"[{cur}]format=rgba[{cur}r]")
    cur = f"{cur}r"
    mask = c.get("mask")
    alpha_parts: List[str] = []
    if mask:
        path = g.scratch / f"mask_{g.uid}_{len(g.temp_files)}.png"
        path.write_bytes(masks.png(mask, fw, fh))
        g.temp_files.append(path)
        mi = g.add_input("-loop", "1", "-framerate", f"{fps:.3f}", "-t", f"{stream_len:.4f}", "-i", str(path))
        ml = g.label("mk")
        g.add(f"[{mi}:v]alphaextract,format=gray,fps={fps:.3f},trim=duration={stream_len:.4f},setpts=PTS-STARTPTS[{ml}]")
        alpha_parts.append(ml)
    if ko:
        expr = kf_expr([(a, _clamp(b, 0, 1), e) for a, b, e in ko], base_op, ct_geq)
        ol = g.label("op")
        g.add(f"color=c=white:s=16x16:r={fps:.3f}:d={stream_len:.4f},format=gray,geq=lum='255*clip({expr},0,1)',scale={fw}:{fh}:flags=neighbor,format=gray[{ol}]")
        alpha_parts.append(ol)
    if alpha_parts:
        mixed = alpha_parts[0]
        for extra in alpha_parts[1:]:
            out = g.label("am")
            g.add(f"[{mixed}][{extra}]blend=all_mode=multiply[{out}]")
            mixed = out
        merged = g.label("pm")
        g.add(f"[{cur}][{mixed}]alphamerge[{merged}]")
        cur = merged
        g.add(f"[{cur}]format=rgba[{cur}f]")
        cur = f"{cur}f"
    chain = _perspective_filters(c, fps, head)
    if ks:
        s_expr = kf_expr([(a, _clamp(b, 0.05, 8), e) for a, b, e in ks], base_scale, ct)
        chain.append(f"scale=w='trunc(iw*({s_expr})/2)*2+2':h='trunc(ih*({s_expr})/2)*2+2':eval=frame")
    elif abs(base_scale - 1) > 1e-6:
        chain.append(f"scale=trunc(iw*{base_scale:.4f}/2)*2:trunc(ih*{base_scale:.4f}/2)*2")
    if kr:
        r_expr = kf_expr(kr, base_rot, ct)
        chain.append(f"rotate=a='({r_expr})*PI/180':ow='ceil(hypot(iw,ih)/2)*2':oh='ceil(hypot(iw,ih)/2)*2':c=none")
    elif abs(base_rot) > 1e-6:
        a = f"{base_rot:.3f}*PI/180"
        chain.append(f"rotate={a}:c=none:ow=rotw({a}):oh=roth({a})")
    if not ko and base_op < 0.999:
        chain.append(f"colorchannelmixer=aa={base_op:.3f}")
    if chain:
        out = g.label("tf")
        g.add(f"[{cur}]{','.join(chain)},format=rgba[{out}]")
        cur = out
    return cur


def _clip_stream(g: _Graph, c: Dict[str, Any], n: int, width: int, height: int, fps: float, head: float, tail: float, role: str, probes: Dict[str, Dict[str, Any]], seam: Tuple[bool, bool] = (False, False)) -> Tuple[str, Optional[str], float]:
    """Build one clip's picture and sound. Returns (video label, sound label or None, stream length).

    `head` / `tail` are extra seconds at either end (for blending transitions). `seam` says whether the clip is joined straight onto
    the one before / after it: the sound then dips for a few milliseconds at that edge, because two pieces of a voice cut apart
    and put together rarely meet at the same sample value, and the jump is heard as a click. On the main track the picture is full frame;
    on an upper track it is a picture with transparency, placed later over what is underneath.
    """
    kind = c.get("kind", "video")
    length = clip_length(c)
    stream_len = head + length + tail
    path = str(c["path"])
    if path not in probes:
        probes[path] = {**probe_media(Path(path)), "lead": picture_lead(Path(path))}
    info = probes[path]
    src_in, src_out = float(c.get("src_in", 0)), float(c.get("src_out", 0))
    speed = _clamp(c.get("speed", 1.0), 0.1, 16.0) if kind == "video" else 1.0
    tag = f"c{n}_{role}"

    # ── 1. the media ──
    vparts: List[str] = []
    aparts: List[str] = []
    sound = kind == "video" and bool(info.get("has_audio")) and not c.get("muted") and _clamp(c.get("volume", 1.0), 0, 4) > 0.001
    pre_tpad: List[str] = []
    if kind == "image":
        i = g.add_input("-loop", "1", "-framerate", f"{fps:.3f}", "-t", f"{stream_len:.4f}", "-i", path)
        g.add(f"[{i}:v]setpts=PTS-STARTPTS,fps={fps:.3f}[{tag}v0]")
        vlabel = f"{tag}v0"
    elif kind == "freeze":
        i = g.add_input("-ss", f"{src_in:.4f}", "-t", "0.5", "-i", path)
        g.add(f"[{i}:v]trim=end_frame=1,setpts=PTS-STARTPTS,fps={fps:.3f},tpad=stop_mode=clone:stop_duration={stream_len:.4f}[{tag}v0]")
        vlabel = f"{tag}v0"
    else:
        pieces, short_head, short_tail = _pieces(c, head, tail, float(info.get("duration") or 0.0))
        for k, p in enumerate(pieces):
            # A piece that starts before the file's first picture frame is read from the top, not seeked (see `editor.Opening`).
            open_at = opening(p["lo"], float(info.get("lead") or 0.0))
            i = g.add_input(*open_at.input_args(p["hi"] - p["lo"], 4), "-i", path)
            v: List[str] = [open_at.video_head()] if open_at.video_head() else []
            if p["reverse"]:
                v.append("reverse")
            v += ["setpts=PTS-STARTPTS"]
            if abs(p["speed"] - 1) > 1e-6:
                v.append(f"setpts=PTS/{p['speed']:.6f}")
            v.append(f"fps={fps:.3f}")
            g.add(f"[{i}:v]{','.join(v)}[{tag}p{k}]")
            vparts.append(f"[{tag}p{k}]")
            if sound:
                a: List[str] = [open_at.audio_head()] if open_at.audio_head() else []
                if p["reverse"]:
                    a.append("areverse")
                a += ["asetpts=PTS-STARTPTS", *_atempo_chain(p["speed"]), f"aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo"]
                g.add(f"[{i}:a]{','.join(a)}[{tag}q{k}]")
                aparts.append(f"[{tag}q{k}]")
        if len(vparts) > 1:
            g.add(f"{''.join(vparts)}concat=n={len(vparts)}:v=1:a=0[{tag}v0]")
            vlabel = f"{tag}v0"
        else:
            vlabel = vparts[0].strip("[]")
        pad: List[str] = []
        if short_head > 0.01:
            pad.append(f"start_mode=clone:start_duration={short_head:.4f}")
        if short_tail > 0.01:
            pad.append(f"stop_mode=clone:stop_duration={short_tail:.4f}")
        if pad:
            g.add(f"[{vlabel}]tpad={':'.join(pad)}[{tag}v1]")
            vlabel = f"{tag}v1"
        if sound:
            seq: List[str] = []
            if short_head > 0.01:
                _silence(g, short_head, f"{tag}sh")
                seq.append(f"[{tag}sh]")
            seq += aparts
            if short_tail > 0.01:
                _silence(g, short_tail, f"{tag}st")
                seq.append(f"[{tag}st]")
            if len(seq) > 1:
                g.add(f"{''.join(seq)}concat=n={len(seq)}:v=0:a=1[{tag}a0]")
                aparts = [f"[{tag}a0]"]
            else:
                aparts = seq

    # ── 2. filters, look, fit ──
    fw, fh = _fit_size(info, width, height)
    chain: List[str] = []
    tr = c.get("transform") or {}
    if tr.get("hflip"):
        chain.append("hflip")
    if tr.get("vflip"):
        chain.append("vflip")
    chain += _basic_look_filters(c.get("filters") or {})
    chain += look_filters(c.get("look"), _clamp(c.get("look_strength", 1.0), 0, 1))
    chain += adjust_filters(c.get("adjust"))
    chain += [f"scale={fw}:{fh}:flags=bicubic", "setsar=1"]
    fade_in, fade_out = _clamp(c.get("fade_in", 0), 0, length), _clamp(c.get("fade_out", 0), 0, length)
    flat = role == "main" and is_still(c)
    if flat:
        chain.append(f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black")
        if fade_in > 0.01:
            chain.append(f"fade=t=in:st={head:.3f}:d={fade_in:.3f}")
        if fade_out > 0.01:
            chain.append(f"fade=t=out:st={max(0.0, head + length - fade_out):.3f}:d={fade_out:.3f}")
        chain += [f"trim=duration={stream_len:.4f}", "setpts=PTS-STARTPTS", "format=yuv420p", "settb=AVTB"]
        g.add(f"[{vlabel}]{','.join(chain)}[{tag}v]")
        out_label = f"{tag}v"
    else:
        g.add(f"[{vlabel}]{','.join(chain)}[{tag}f]")
        picture = _transform_stage(g, c, f"{tag}f", fw, fh, fps, stream_len, head)
        fades: List[str] = []
        if fade_in > 0.01:
            fades.append(f"fade=t=in:st={head:.3f}:d={fade_in:.3f}:alpha=1")
        if fade_out > 0.01:
            fades.append(f"fade=t=out:st={max(0.0, head + length - fade_out):.3f}:d={fade_out:.3f}:alpha=1")
        fades += [f"trim=duration={stream_len:.4f}", "setpts=PTS-STARTPTS", "settb=AVTB"]
        g.add(f"[{picture}]{','.join(fades)}[{tag}t]")
        if role == "main":
            ct = f"t-{head:.5f}" if head else "t"
            px, py = _position(c, width, height, ct)
            g.add(f"color=c=black:s={width}x{height}:r={fps:.3f}:d={stream_len:.4f},format=yuv420p,setsar=1[{tag}bg]")
            g.add(f"[{tag}bg][{tag}t]overlay=x='{px}':y='{py}':shortest=1:format=auto,format=yuv420p,setsar=1,settb=AVTB[{tag}v]")
            out_label = f"{tag}v"
        else:
            out_label = f"{tag}t"

    # ── 3. sound ──
    alabel: Optional[str] = None
    if sound:
        a = []
        volume = _clamp(c.get("volume", 1.0), 0.0, 4.0)
        if abs(volume - 1) > 1e-3:
            a.append(f"volume={volume:.3f}")
        if fade_in > 0.01:
            a.append(f"afade=t=in:st={head:.3f}:d={fade_in:.3f}")
        elif seam[0] and length > 0.1:
            a.append(f"afade=t=in:st={head:.3f}:d={SEAM_FADE:.3f}")
        if fade_out > 0.01:
            a.append(f"afade=t=out:st={max(0.0, head + length - fade_out):.3f}:d={fade_out:.3f}")
        elif seam[1] and length > 0.1:
            a.append(f"afade=t=out:st={max(0.0, head + length - SEAM_FADE):.3f}:d={SEAM_FADE:.3f}")
        a += [f"aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo", f"apad=whole_dur={stream_len:.4f}", f"atrim=duration={stream_len:.4f}", "asetpts=PTS-STARTPTS"]
        src = aparts[0]
        g.add(f"{src}{','.join(a)}[{tag}a]")
        alabel = f"{tag}a"
    elif role == "main":
        _silence(g, stream_len, f"{tag}a")
        alabel = f"{tag}a"
    return out_label, alabel, stream_len


def _position(c: Dict[str, Any], width: int, height: int, time_var: str) -> Tuple[str, str]:
    """Overlay x / y expressions placing the picture's centre (% of the frame, keyframed or fixed)."""
    t = c.get("transform") or {}
    x = kf_expr([(a, _clamp(b, -100, 200), e) for a, b, e in key_points(c, "x")], _clamp(t.get("x", 50.0), -100, 200), time_var)
    y = kf_expr([(a, _clamp(b, -100, 200), e) for a, b, e in key_points(c, "y")], _clamp(t.get("y", 50.0), -100, 200), time_var)
    return f"{width}*({x})/100-w/2", f"{height}*({y})/100-h/2"


def _blend_plan(clips: List[Dict[str, Any]]) -> List[Optional[Tuple[str, float]]]:
    """For each main clip: the blending transition into it (xfade name, seconds) if it has one and touches the clip before it."""
    plan: List[Optional[Tuple[str, float]]] = []
    for n, c in enumerate(clips):
        tr = c.get("transition") or {}
        kind = str(tr.get("type") or "none")
        if n == 0 or kind not in BLEND_TRANSITIONS:
            plan.append(None)
            continue
        prev = clips[n - 1]
        if abs(float(c["start"]) - (float(prev["start"]) + clip_length(prev))) > 0.02:
            plan.append(None)
            continue
        d = min(float(tr.get("duration") or 0.5), 0.9 * clip_length(prev), 0.9 * clip_length(c))
        plan.append((BLEND_TRANSITIONS[kind][1], d) if d >= 0.08 else None)
    return plan


def build_command(clips: List[Dict[str, Any]], out_path: Path, width: int, height: int, fps: float,
                  software: bool = False) -> Tuple[List[str], float, List[Path]]:
    """The ffmpeg command that renders the video tracks, its length in seconds, and scratch files to delete afterwards.
    `software` skips the card, for a retry after it refused the encoder."""
    main = normalize(clips)
    upper = layers_of(clips)
    total = total_seconds(clips)
    encoders = _available_encoders()
    g = _Graph(out_path.parent)
    probes: Dict[str, Dict[str, Any]] = {}
    plan = _blend_plan(main)

    segments: List[Tuple[str, str, float]] = []  # (video label, sound label, seconds): joined one after another
    current: Optional[Tuple[str, str, float]] = None
    cursor = 0.0
    junctions: List[Tuple[float, str]] = []

    def flush() -> None:
        nonlocal current
        if current:
            segments.append(current)
            current = None

    def gap(seconds: float, hint: str) -> None:
        v, a = g.label(f"{hint}v"), g.label(f"{hint}a")
        g.add(f"color=c=black:s={width}x{height}:r={fps:.3f}:d={seconds:.4f},format=yuv420p,setsar=1,settb=AVTB[{v}]")
        _silence(g, seconds, a)
        segments.append((v, a, seconds))

    for n, c in enumerate(main):
        start = float(c["start"])
        if start - cursor > 0.02:
            flush()
            gap(start - cursor, "g")
            cursor = start
        head = plan[n][1] / 2 if plan[n] else 0.0
        tail = plan[n + 1][1] / 2 if n + 1 < len(plan) and plan[n + 1] else 0.0
        touches_prev = n > 0 and not plan[n] and abs(start - (float(main[n - 1]["start"]) + clip_length(main[n - 1]))) <= 0.02
        touches_next = n + 1 < len(main) and not plan[n + 1] and abs(float(main[n + 1]["start"]) - (start + clip_length(c))) <= 0.02
        v, a, stream_len = _clip_stream(g, c, n, width, height, fps, head, tail, "main", probes, (touches_prev, touches_next))
        assert a is not None
        if plan[n] and current:
            name, d = plan[n]  # type: ignore[misc]
            cv, ca, clen = current
            xv, xa = g.label("xv"), g.label("xa")
            # Joining speed segments or overlaying a transformed clip can drop its frame-rate metadata.
            # Normalize both sides at the join, including the output of a previous transition.
            left, right = g.label("xf_left"), g.label("xf_right")
            g.add(f"[{cv}]fps={fps:.3f},settb=AVTB[{left}]")
            g.add(f"[{v}]fps={fps:.3f},settb=AVTB[{right}]")
            g.add(f"[{left}][{right}]xfade=transition={name}:duration={d:.4f}:offset={max(0.0, clen - d):.4f},format=yuv420p,setsar=1,settb=AVTB[{xv}]")
            g.add(f"[{ca}][{a}]acrossfade=d={d:.4f}:c1=tri:c2=tri[{xa}]")
            current = (xv, xa, clen + stream_len - d)
        else:
            flush()
            current = (v, a, stream_len)
            tr = c.get("transition") or {}
            if n > 0 and str(tr.get("type") or "none") not in ("none", "") and str(tr.get("type")) not in BLEND_TRANSITIONS and abs(start - cursor) < 0.02 and cursor > 0:
                junctions.append((cursor, str(tr["type"])))
        cursor = start + clip_length(c)
    flush()
    if total - cursor > 0.02:
        gap(total - cursor, "e")

    joined = "".join(f"[{v}][{a}]" for v, a, _ in segments)
    if len(segments) == 1:
        g.add(f"[{segments[0][0]}]null[vcat];[{segments[0][1]}]anull[acat]")
    else:
        g.add(f"{joined}concat=n={len(segments)}:v=1:a=1[vcat][acat]")
    current_v = "vcat"
    for kind in dict.fromkeys(k for _, k in junctions):
        fx = cut_transition_filters(kind, [t for t, k in junctions if k == kind], width, height)
        if fx:
            nxt = f"vt{kind}"
            g.add(f"[{current_v}]{','.join(fx)}[{nxt}]")
            current_v = nxt

    # ── upper tracks, back to front ──
    mix: List[str] = []
    for k, c in enumerate(upper):
        start = float(c["start"])
        length = clip_length(c)
        v, a, stream_len = _clip_stream(g, c, 100 + k, width, height, fps, 0.0, 0.0, "layer", probes)
        shifted = g.label("ls")
        g.add(f"[{v}]setpts=PTS+{start:.4f}/TB[{shifted}]")
        px, py = _position(c, width, height, f"t-{start:.5f}")
        window = f"between(t,{start:.4f},{start + length:.4f})"
        mode = str(c.get("blend") or "normal")
        out = g.label("lv")
        if mode in BLEND_MODES:
            neutral = NEUTRAL.get(mode, "black")
            canvas = g.label("lc")
            g.add(f"color=c={neutral}:s={width}x{height}:r={fps:.3f}:d={stream_len:.4f},format=rgba,settb=AVTB,setpts=PTS+{start:.4f}/TB[{canvas}]")
            full = g.label("lf")
            g.add(f"[{canvas}][{shifted}]overlay=x='{px}':y='{py}':eof_action=pass:format=auto,format=gbrp[{full}]")
            base = g.label("lb")
            g.add(f"[{current_v}]format=gbrp[{base}]")
            g.add(f"[{base}][{full}]blend=all_mode={BLEND_MODES[mode]}:enable='{window}':eof_action=pass,format=yuv420p,setsar=1[{out}]")
        else:
            g.add(f"[{current_v}][{shifted}]overlay=x='{px}':y='{py}':enable='{window}':eof_action=pass:format=auto,format=yuv420p,setsar=1[{out}]")
        current_v = out
        if a:
            mixed = g.label("la")
            g.add(f"[{a}]adelay={int(round(start * 1000))}:all=1[{mixed}]")
            mix.append(mixed)
    final_a = "acat"
    if mix:
        g.add(f"[acat]{''.join(f'[{m}]' for m in mix)}amix=inputs={len(mix) + 1}:duration=longest:normalize=0:dropout_transition=0[amix]")
        final_a = "amix"

    cmd: List[str] = ["ffmpeg", "-y", *g.inputs, "-filter_complex", ";".join(g.parts), "-map", f"[{current_v}]", "-map", f"[{final_a}]"]
    if not software and "h264_nvenc" in encoders:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "14", "-b:v", "0", "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "pcm_s16le", "-t", f"{total + 0.02:.3f}", str(out_path)]
    return cmd, total, g.temp_files


def canvas_for(clips: List[Dict[str, Any]]) -> Tuple[int, int, float]:
    """Width, height and frame rate of the video: those of the first video clip of the main track (its shape as it is shown)."""
    main = normalize(clips) or layers_of(clips)
    for c in main:
        if c.get("kind", "video") != "image":
            info = probe_media(Path(str(c["path"])))
            fps = info.get("fps") or 30.0
            return _even(info["width"]), _even(info["height"]), float(_clamp(fps, 24, 60))
    for c in main:
        info = probe_media(Path(str(c["path"])))
        return _even(info["width"] or 1080), _even(info["height"] or 1920), 30.0
    return 1080, 1920, 30.0


def compose_main(clips: List[Dict[str, Any]], out_path: Path, progress: Optional[Callable[[Dict[str, Any]], None]] = None) -> float:
    """Render the video tracks to `out_path` (an .mkv). Returns its length in seconds."""
    if not normalize(clips):
        raise ValueError("The main track is empty: add a video first.")
    for c in clips:
        if not Path(str(c.get("path", ""))).is_file():
            raise ValueError(f"A clip's file is missing: {c.get('name') or c.get('path')}")
    width, height, fps = canvas_for(clips)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def render(software: bool) -> Tuple[bool, str, float, List[Path]]:
        """Run one ffmpeg attempt; returns `(finished, last error lines, length, scratch files)`."""
        cmd, total, scratch = build_command(clips, out_path, width, height, fps, software=software)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        tail: List[str] = []
        try:
            while True:
                line = proc.stderr.readline() if proc.stderr else ""
                if not line:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.01)
                    continue
                tail = (tail + [line])[-25:]
                m = PROGRESS_RE.search(line)
                if m and progress:
                    progress({"stage": "composing", "percent": min(99.0, round(_time_to_seconds(m.group("time")) / max(0.1, total) * 100.0, 1)), "message": "putting the clips together"})
            return proc.wait() == 0, "".join(tail), total, scratch
        finally:
            if proc.poll() is None:
                proc.kill()
            for stream in (proc.stdout, proc.stderr):
                if stream:
                    stream.close()

    done, tail, total, scratch = render(software=False)
    for path in scratch:
        path.unlink(missing_ok=True)
    if not done and "h264_nvenc" in _available_encoders() and hwenc.gpu_failed(tail):
        # A loaded model can leave the card without room for the encoder; the timeline still renders on the processor.
        out_path.unlink(missing_ok=True)
        done, tail, total, scratch = render(software=True)
        for path in scratch:
            path.unlink(missing_ok=True)
    if not done:
        raise RuntimeError("Putting the clips together failed:\n" + tail)
    if not out_path.is_file() or out_path.stat().st_size < 512:
        raise RuntimeError("Putting the clips together produced an empty file:\n" + tail)
    return total
