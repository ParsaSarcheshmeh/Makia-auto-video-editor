"""Framing: how an educational talking-head video keeps the eye busy without tiring it.

A static shot of one person talking for two minutes is dull; editors fight that by changing the *framing* every few seconds
(wide, a push-in to about 110%, wide again, a tighter 120%...) and by timing each change to something that hides it: a jump cut,
a picture cutaway, the start of a new sentence. Auto Edit's tighten step makes many jump cuts, so the same trick also makes those
cuts look intentional instead of like a stutter in the head position.

`plan()` turns the speech and the edit decisions into a list of zoom segments (the shape `effects.zoom_moment_filters` draws):

  shots       the framing schedule. Candidate switch points are weighted:
                4  inside a full-screen picture (the viewer cannot see the change)
                3  right after a cut the tighten step made (the cut already jumps)
                2  the start of a sentence after a pause
                1  any other subtitle start
              A shot lasts at least `min_shot` seconds *on screen* (time after the cuts) and at most `max_shot`: after `min_shot`
              the heaviest candidate inside the window wins, and a candidate is forced at `max_shot`. The levels cycle through
              a pattern that always passes through a wide shot between two push-ins (so two zoom segments never overlap), and the
              first shot is a push-in: a video that opens slightly tight grabs attention.
              A push-in is SHORT and a wide shot is not: `zoom_shot` gives the push-in its own, shorter limits, so the eye
              gets many brief punches instead of long stretches spent zoomed in. Push-ins go 15% to 35% into the picture.
  switching   a switch hidden by a cut or picture is hard (0.04 s); one in plain view is a smooth 0.45 s push.
  emphasis    zooms the director chose for stressed sentences stay as they are; shots are trimmed around them.
  the face    the presenter is found in a few frames (the pose model that is already installed, `models/ai/subject`); every zoom
              pushes toward the face, not toward the middle of the frame, and a presenter who already fills the frame is zoomed less.
  taste       how many of the zooms this user kept in earlier reviews (taste.py) stretches or tightens the shots.

Everything but the face search is plain arithmetic on times, tested in backend/test_framing.py.
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("videostudio.auto.framing")

ZOOM_MIN, ZOOM_MAX = 1.15, 1.35  # a push-in goes at least 15% and at most 35% into the picture: less is not seen, more crops the presenter
STYLES: Dict[str, Dict[str, Any]] = {
    # levels: the scale of each shot in turn (1.0 = the shot as filmed); the cycle always returns to 1.0 between push-ins.
    # min_shot / max_shot: seconds a WIDE shot lasts; zoom_shot: (min, max) seconds a PUSH-IN lasts, 45% shorter than a wide one.
    # A push-in plus the wide shot after it takes 1.3 times less time than two equal shots did, so there are 30% more push-ins.
    "calm": {"min_shot": 7.0, "max_shot": 18.0, "zoom_shot": (3.9, 9.9), "levels": (1.15, 1.0, 1.22, 1.0)},
    "balanced": {"min_shot": 4.5, "max_shot": 11.0, "zoom_shot": (2.5, 6.0), "levels": (1.15, 1.0, 1.25, 1.0, 1.35, 1.0, 1.2, 1.0)},
    "dynamic": {"min_shot": 3.0, "max_shot": 7.5, "zoom_shot": (1.65, 4.1), "levels": (1.18, 1.0, 1.35, 1.0, 1.25, 1.0, 1.15, 1.0, 1.3, 1.0)},
}
# Seconds a framing switch takes. HARD is only for the first and last frame of the video, where there is nothing to switch
# from. A switch at a jump cut or under a picture used to be HARD too ("the cut hides it"), but most of the cuts the tighten
# step makes remove a fraction of a second, the picture barely jumps, and the zoom then reads as a sudden snap: every switch
# a viewer can be watching is eased. QUICK starts on the cut and is over before a picture leaves; SOFT is the unhurried one.
HARD, QUICK, SOFT = 0.04, 0.3, 0.45
MIN_SEAM_CUT = 0.25              # a cut shorter than this does not jump visibly
MIN_SEGMENT = 1.2                # a zoom segment shorter than this is not worth drawing
MAX_ZOOMS = 60                   # the export draws at most 80 zooms (effects.zoom_moment_filters)
FACE_POINTS = (0, 1, 2)          # nose and both eyes in the pose model's 17 keypoints


# ─────────────────────────────────────────────────────────────
# Finding the presenter
# ─────────────────────────────────────────────────────────────
_SESSION: Any = None


def _pose_session() -> Any:
    global _SESSION
    if _SESSION is None:
        import onnxruntime as ort

        from ai import catalog

        path = catalog.MODELS_DIR / "subject" / "yolo_pose_nano.onnx"
        if not path.is_file():
            raise FileNotFoundError(path)
        _SESSION = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return _SESSION


def _grab(video: Path, at: float, side: int = 640) -> Optional[np.ndarray]:
    """One frame as an RGB array whose longer side is `side` pixels (None when ffmpeg cannot read it)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, at):.3f}", "-i", str(video), "-frames:v", "1", "-vf", f"scale='if(gt(iw,ih),{side},-2)':'if(gt(iw,ih),-2,{side})'", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                         capture_output=True, timeout=60).stdout
    if not raw:
        return None
    import cv2

    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else img[:, :, ::-1]


def presenter_in(rgb: np.ndarray) -> Optional[Dict[str, float]]:
    """The most confident person in one frame: face centre (`fx`, `fy`, fractions of the frame) and the person's height `bh`.

    The pose model takes a 640x640 canvas with the picture in its top-left corner, and answers 300 candidates of
    [x1 y1 x2 y2 score class then 17 keypoints x y visibility], all as fractions of that canvas. The face centre is the mean
    of the nose and eyes.
    """
    h, w = rgb.shape[:2]
    scale = 640.0 / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    import cv2

    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh))
    out = _pose_session().run(None, {"pixel_values": (canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)})[0][0]
    best = out[int(np.argmax(out[:, 4]))]
    if float(best[4]) < 0.5:
        return None
    pts = np.array([[best[6 + 3 * k], best[7 + 3 * k]] for k in FACE_POINTS], dtype=np.float32)
    fx, fy = float(pts[:, 0].mean()) * 640.0 / nw, float(pts[:, 1].mean()) * 640.0 / nh
    bh = (float(best[3]) - float(best[1])) * 640.0 / nh
    if not (0.0 < fx < 1.0 and 0.0 < fy < 1.0) or bh <= 0.05:
        return None
    return {"fx": fx, "fy": fy, "bh": min(1.0, bh)}


def find_presenter(video: Path, start: float, end: float, samples: int = 9) -> Optional[Dict[str, float]]:
    """Where the presenter's face is, from `samples` frames between `start` and `end`: the median over the frames that have one.

    Returns None when fewer than a third of the frames show a person (then zooms go toward the middle, slightly above it).
    """
    try:
        _pose_session()
    except Exception as exc:  # no model / no runtime: framing still works, toward the middle
        log.warning("presenter search skipped: %s", exc)
        return None
    found: List[Dict[str, float]] = []
    span = max(0.5, end - start)
    for k in range(samples):
        frame = _grab(video, start + span * (k + 0.5) / samples)
        if frame is None:
            continue
        try:
            hit = presenter_in(frame)
        except Exception as exc:
            log.warning("pose model failed: %s", exc)
            return None
        if hit:
            found.append(hit)
    if len(found) * 3 < samples:
        return None
    return {"fx": round(float(np.median([f["fx"] for f in found])), 3), "fy": round(float(np.median([f["fy"] for f in found])), 3),
            "bh": round(float(np.median([f["bh"] for f in found])), 3), "hits": len(found), "frames": samples}


# ─────────────────────────────────────────────────────────────
# The schedule
# ─────────────────────────────────────────────────────────────
def _on_screen(a: float, b: float, cuts: List[Tuple[float, float]]) -> float:
    """Seconds between `a` and `b` that survive the cuts."""
    return max(0.0, (b - a) - sum(max(0.0, min(b, y) - max(a, x)) for x, y in cuts))


def candidates(lines: List[Tuple[float, float]], cuts: List[Tuple[float, float]], cutaways: List[Tuple[float, float]], t0: float, t_end: float) -> List[Tuple[float, int, str]]:
    """Possible switch points `(time, weight, kind)` sorted by time (see the module docstring for the weights)."""
    out: List[Tuple[float, int, str]] = []
    for a, b in cuts:
        if b - a >= MIN_SEAM_CUT and t0 < b < t_end:
            out.append((b, 3, "seam"))
    for a, b in cutaways:
        if b - a >= 1.0 and t0 < a + 0.4 < t_end:
            out.append((a + 0.4, 4, "hidden"))
    prev_end = None
    for s, e in lines:
        if t0 < s < t_end:
            out.append((s, 2 if prev_end is not None and s - prev_end >= 0.35 else 1, "sentence"))
        prev_end = e
    return sorted(out, key=lambda c: c[0])


def schedule(cands: List[Tuple[float, int, str]], cuts: List[Tuple[float, float]], t0: float, t_end: float, min_shot: float, max_shot: float,
             limits: Optional[Any] = None) -> List[Tuple[float, str]]:
    """Switch times `(time, kind)`, the first being `(t0, "start")`. Every shot lasts min_shot..max_shot seconds on screen when it can.

    From a switch, the window opens when `min_shot` seconds have been shown and closes at `max_shot`. The heaviest candidate in the
    window wins (the earliest among equals); when the window holds none, the first candidate after it does.
    `limits(k)` may give shot number `k` (0 = the first) its own `(min, max)`: push-ins are kept shorter than wide shots that way.
    """
    switches: List[Tuple[float, str]] = [(t0, "start")]
    i = 0
    while True:
        last = switches[-1][0]
        if limits is not None:
            min_shot, max_shot = limits(len(switches) - 1)
        window = [c for c in cands if c[0] > last and _on_screen(last, c[0], cuts) >= min_shot]
        if not window:
            break
        inside = [c for c in window if _on_screen(last, c[0], cuts) <= max_shot]
        pick = max(inside, key=lambda c: (c[1], -c[0])) if inside else window[0]
        if _on_screen(pick[0], t_end, cuts) < min_shot * 0.6:      # the last shot would be a stub: let this one run to the end
            break
        switches.append((pick[0], pick[2]))
        i += 1
        if i > 400:
            break
    return switches


def amount_for(scale: float) -> float:
    """The zoom amount (0..1) that gives `scale` (1.11 = +11%) in effects.zoom_moment_filters (+5% .. +45%)."""
    return round(max(0.0, min(1.0, (scale - 1.0 - 0.05) / 0.4)), 3)


def plan(lines: List[Tuple[float, float]], cuts: List[List[float]], cutaways: List[Tuple[float, float]], emphasis: List[Dict[str, Any]], t0: float, t_end: float,
         style: str = "balanced", face: Optional[Dict[str, float]] = None, zoom_scale: float = 1.0) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The zooms of the whole video (shots and the director's emphasis zooms, sorted) and a report of what the schedule did.

    `lines` are the (start, end) seconds of each subtitle, `cuts` the stretches the tighten step removes, `cutaways` the full-screen
    pictures, `emphasis` zooms already chosen for stressed sentences (kept as they are), `zoom_scale` > 1 asks for more changes and < 1
    for fewer (what this user kept before).
    """
    cfg = STYLES.get(style, STYLES["balanced"])
    cut_list = sorted((float(a), float(b)) for a, b in cuts if float(b) > float(a))
    cands = candidates(lines, cut_list, cutaways, t0, t_end)
    min_shot, max_shot = cfg["min_shot"] / max(0.5, zoom_scale), cfg["max_shot"] / max(0.5, zoom_scale)
    zoom_min, zoom_max = (v / max(0.5, zoom_scale) for v in cfg.get("zoom_shot", (cfg["min_shot"], cfg["max_shot"])))
    levels = list(cfg["levels"])
    if face and face.get("bh"):
        cap = max(ZOOM_MIN, min(ZOOM_MAX, 0.95 / float(face["bh"])))      # a presenter who already fills the frame gets less, never under 15%
        levels = [min(v, cap) if v > 1.0 else v for v in levels]
    fx = round(float(face["fx"]), 3) if face else 0.5
    fy = round(float(face["fy"]), 3) if face else 0.42                    # faces sit above the middle of a frame
    stretch = 1.0
    while True:
        # Shot k is a push-in when its level is above 1.0: it gets the short limits, a wide shot the long ones.
        limits = lambda k: ((zoom_min * stretch, zoom_max * stretch) if levels[k % len(levels)] > 1.0 else (min_shot, max_shot))  # noqa: E731
        sw = schedule(cands, cut_list, t0, t_end, min_shot, max_shot, limits)
        shots: List[Dict[str, Any]] = []
        for k, (t, kind) in enumerate(sw):
            end, end_kind = (sw[k + 1] if k + 1 < len(sw) else (t_end, "end"))
            level = levels[k % len(levels)]
            shots.append({"start": t, "end": end, "scale": level, "in": kind, "out": end_kind})
        zoomed = [s for s in shots if s["scale"] > 1.0 + 1e-6]
        if len(zoomed) + len(emphasis) <= MAX_ZOOMS or min_shot > 60:
            break
        min_shot, max_shot, stretch = min_shot * 1.25, max_shot * 1.25, stretch * 1.25

    hold = [(float(e["start"]) - 0.3, float(e["end"]) + 0.3) for e in emphasis]
    zooms: List[Dict[str, Any]] = []
    for s in zoomed:
        pieces = [(s["start"], s["end"], s["in"], s["out"])]
        for ha, hb in hold:                                                # shots make room for the emphasis zooms
            nxt = []
            for a, b, ik, ok in pieces:
                if hb <= a or ha >= b:
                    nxt.append((a, b, ik, ok))
                    continue
                if ha - a >= MIN_SEGMENT:
                    nxt.append((a, ha, ik, "emphasis"))
                if b - hb >= MIN_SEGMENT:
                    nxt.append((hb, b, "emphasis", ok))
            pieces = nxt
        for a, b, ik, ok in pieces:
            if b - a < MIN_SEGMENT:
                continue
            hidden = lambda kind: HARD if kind in ("start", "end") else QUICK if kind in ("seam", "hidden") else SOFT  # noqa: E731
            zooms.append({"start": round(a, 2), "end": round(b, 2), "amount": amount_for(s["scale"]), "ramp_in": hidden(ik),
                          "ramp_out": hidden(ok), "fx": fx, "fy": fy, "kind": "shot"})
    for e in emphasis:
        zooms.append({**{k: v for k, v in e.items() if k != "why"}, "fx": fx, "fy": fy, "kind": "emphasis", **({"why": e["why"]} if e.get("why") else {})})
    zooms.sort(key=lambda z: z["start"])

    shown = sum(_on_screen(z["start"], z["end"], cut_list) for z in zooms)
    total = max(1.0, _on_screen(t0, t_end, cut_list))
    report = {"style": style, "shots": len(shots), "zoomed_shots": len(zoomed), "emphasis": len(emphasis), "zoom_share": round(shown / total, 3),
              "hidden_switches": sum(1 for _, k in sw if k in ("seam", "hidden")), "face": face or None, "anchor": [fx, fy], "min_shot": round(min_shot, 1), "zoom_shot": [round(zoom_min * stretch, 1), round(zoom_max * stretch, 1)],
              "longest_shot": round(max((_on_screen(s["start"], s["end"], cut_list) for s in shots), default=0.0), 1)}
    return zooms, report
