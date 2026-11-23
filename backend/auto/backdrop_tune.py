"""Correcting, by hand, what stays in front of a new background (the "tune" window of BG Replace).

`backdrop.study` decides by itself what belongs to the scene and what is wall. This module is for the cases where the user
wants it otherwise: keep the portrait on the wall, take the box off the table. Three ways to say so, all ending in the same
thing, a *mark* (an area of the picture plus "keep" or "remove") stored for that video and applied by `backdrop.with_tweaks`:

    a click      SlimSAM, a promptable segmentation model already on disk, turns a point into the outline of the thing under it
    a box        the same model, asked at the middle of the box; the answer is cut to the box
    a sentence   the Auto Edit model splits the sentence into things to keep and things to remove ("keep the painting, take the
                 blue box away"). SlimSAM proposes every distinct region of the picture; each is cut out, shown to the model
                 on its own, and the model is asked yes or no whether it is that thing. The answer is read as a probability,
                 so a thing that is not in the picture is reported as not found instead of some region being picked anyway.
                 (Asking the model for coordinates put boxes a tenth of the picture away from the thing; showing it the whole
                 picture with one region lit up gave 0.75-0.85 for half the regions. Cut out, the right one scores 1.0 and
                 the rest under 0.2.)

Everything works on one frame of the video (from 40% in: people have settled and are mid-sentence). Looking at a video costs a
quarter of a minute (`backdrop.study`), so the last video looked at is kept in memory with its frame and its SlimSAM picture
code; every click after the first answers in well under a second.

    state = act(video, "open", backdrop_id="library_warm")
    state = act(video, "click", x=0.14, y=0.2, mode="keep")       # x, y from 0 to 1 across and down the picture
    state = act(video, "text", text="remove the blue box")
    state = act(video, "undo") / act(video, "reset")
    -> {ok, why, marks: [{mode, label}], preview: Path, frame: Path, notes: [..]}
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import backdrop

GRID = (6, 10)              # points across and down at which SlimSAM is asked "what is here" to propose regions
MIN_AREA, MAX_AREA = 0.002, 0.6     # share of the picture a proposed region may cover (a speck is noise, nearly everything is no thing)
MAX_REGIONS = 40            # proposed regions kept (each costs one question to the model per thing described)
SAY_YES = 0.55              # how sure the model must be that a region is the thing described

_lock = threading.Lock()
_open: Dict[str, Any] = {}          # the one video being tuned: {key, scene, frame, embed, pos, scale, candidates}


def _sam(name: str) -> Any:
    return backdrop._session(f"slimsam_{name}.onnx", 8)


def _embed(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """SlimSAM's code for a picture (made once, then every click is cheap), and the factor from picture pixels to its 1024 square."""
    import cv2

    h, w = frame.shape[:2]
    k = 1024.0 / max(h, w)
    nw, nh = round(w * k), round(h * k)
    x = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32)
    x = (x - np.array([123.675, 116.28, 103.53], np.float32)) / np.array([58.395, 57.12, 57.375], np.float32)
    canvas = np.zeros((1024, 1024, 3), np.float32)
    canvas[:nh, :nw] = x
    embed, pos = _sam("encoder").run(None, {"pixel_values": canvas.transpose(2, 0, 1)[None]})
    return embed, pos, k


def _masks_at(sess: Dict[str, Any], points: List[Tuple[float, float]]) -> List[List[Tuple[float, np.ndarray]]]:
    """For each point (in picture pixels): the three outlines SlimSAM offers of what is there (a part, the thing, the thing with
    its surroundings), each as (the model's own confidence in it, mask at half the picture's size, float 0/1), surest first."""
    import cv2

    h, w = sess["frame"].shape[:2]
    k = sess["scale"]
    pts = (np.array(points, np.float32) * k)[None, :, None, :]
    lab = np.ones((1, len(points), 1), np.int64)
    iou, masks = _sam("decoder").run(None, {"input_points": pts, "input_labels": lab, "image_embeddings": sess["embed"], "image_positional_embeddings": sess["pos"]})
    nh, nw = round(h * k), round(w * k)
    out = []
    for n in range(len(points)):
        row = []
        for j in np.argsort(-iou[0, n]):
            big = cv2.resize(masks[0, n, j], (1024, 1024), interpolation=cv2.INTER_LINEAR)[:nh, :nw]
            row.append((float(iou[0, n, j]), (cv2.resize(big, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR) > 0).astype(np.float32)))
        out.append(row)
    return out


def session(video: Path) -> Dict[str, Any]:
    """The video as this module works on it (studied, one frame read, SlimSAM's code made): from memory when it is the one
    opened last, otherwise made now. `{"ok": False, "why": ...}` when the video's background cannot be replaced."""
    key = backdrop.video_key(video)
    with _lock:
        if _open.get("key") == key:
            return _open
    scene = backdrop.study(video)
    if not scene["ok"]:
        return {"ok": False, "why": scene["why"]}
    frame = backdrop._grab(video, scene["duration"] * 0.4, scene["width"], scene["height"])
    if frame is None:
        return {"ok": False, "why": "the video could not be read"}
    embed, pos, scale = _embed(frame)
    made = {"ok": True, "key": key, "video": str(video), "scene": scene, "frame": frame, "embed": embed, "pos": pos, "scale": scale, "candidates": None}
    with _lock:
        _open.clear()
        _open.update(made)
        return _open


def forget() -> None:
    """Drop the video kept in memory and the loaded models."""
    with _lock:
        _open.clear()
    backdrop.release()


def region_at(sess: Dict[str, Any], x: float, y: float) -> Optional[np.ndarray]:
    """The outline of the thing at (x, y), each 0..1 across and down the picture. None when nothing sensible is there."""
    h, w = sess["frame"].shape[:2]
    score, mask = _masks_at(sess, [(min(max(x, 0.0), 1.0) * (w - 1), min(max(y, 0.0), 1.0) * (h - 1))])[0][0]
    return mask if score > 0.5 and float(mask.mean()) > 0.0005 else None


def candidates(sess: Dict[str, Any]) -> List[np.ndarray]:
    """Every distinct region of the picture SlimSAM proposes, biggest first: asked at a grid of points, all three outlines of each
    point taken (a painting is often only the "part" outline of a point whose surest outline is painting plus wall). Answers
    that are a speck, nearly the whole picture or (four fifths overlap) the same as one already taken are dropped."""
    if sess.get("candidates") is not None:
        return sess["candidates"]
    h, w = sess["frame"].shape[:2]
    pts = [((i + 0.5) / GRID[0] * w, (j + 0.5) / GRID[1] * h) for j in range(GRID[1]) for i in range(GRID[0])]
    offered = [r for row in _masks_at(sess, pts) for r in row if r[0] >= 0.8 and MIN_AREA <= float(r[1].mean()) <= MAX_AREA]
    found: List[np.ndarray] = []
    for _, mask in sorted(offered, key=lambda r: -r[0]):
        if not any(float((mask * m).sum()) / max(1.0, float(np.maximum(mask, m).sum())) > 0.8 for m in found):
            found.append(mask)
        if len(found) >= MAX_REGIONS:
            break
    sess["candidates"] = sorted(found, key=lambda m: -float(m.sum()))
    return sess["candidates"]


def _cut_out(frame: np.ndarray, mask: np.ndarray) -> bytes:
    """One region as the model is shown it: cropped to the region with a little room around it, everything that is not the region
    faded to pale grey, as a JPEG."""
    import cv2

    h, w = frame.shape[:2]
    m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    ys, xs = np.where(m)
    if ys.size == 0:
        return b""
    pad = int(0.15 * max(ys.max() - ys.min(), xs.max() - xs.min())) + 8
    y0, y1, x0, x1 = max(0, ys.min() - pad), min(h, ys.max() + pad), max(0, xs.min() - pad), min(w, xs.max() + pad)
    crop, inside = frame[y0:y1, x0:x1].copy(), m[y0:y1, x0:x1]
    crop[~inside] = (crop[~inside] * 0.25 + 190).astype(np.uint8)
    k = 448.0 / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(32, round(crop.shape[1] * k)), max(32, round(crop.shape[0] * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    return cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


_SPLIT_SCHEMA = {
    "type": "object",
    "properties": {"things": {"type": "array", "maxItems": 6, "items": {
        "type": "object",
        "properties": {"action": {"type": "string", "enum": ["keep", "remove"]}, "thing": {"type": "string", "maxLength": 60}},
        "required": ["action", "thing"]}}},
    "required": ["things"],
}
_SPLIT_SYSTEM = (
    "Someone is replacing the background of a video of a person sitting and talking. In their own words, in any language, they say which things in the picture "
    "must stay in front of the new background and which must go. List every thing they mention as a short English noun phrase a stranger could find in the "
    "picture (\"the blue box on the table\", \"the framed painting\"), with `keep` or `remove`. A thing they want to stay, be kept, not be touched: keep. A thing "
    "they want gone, hidden, deleted, replaced: remove. Do not list the background or the wall as a whole, and do not invent things they did not mention."
)


def find_described(sess: Dict[str, Any], text: str, language: str = "fa") -> Tuple[List[Dict[str, Any]], List[str]]:
    """Marks for a sentence such as "keep the painting, remove the blue box": `([{mode, label, mask}], notes)`. A thing that no
    region of the picture is, in the model's judgement, goes into the notes instead."""
    from . import brain

    data, meta = brain.ask_json(_SPLIT_SYSTEM, text.strip()[:400], _SPLIT_SCHEMA, temperature=0.0, max_tokens=250, language=language)
    things = [(t.get("action"), str(t.get("thing", "")).strip()) for t in (data or {}).get("things", []) if isinstance(t, dict)]
    things = [(a, t) for a, t in things if a in ("keep", "remove") and len(t) >= 2]
    if not things:
        return [], ["I could not tell which things you mean" + (f" ({meta.get('error')})" if meta.get("error") else "") + ". Name them, for example: remove the blue box."]
    regions = candidates(sess)
    cuts = [_cut_out(sess["frame"], m) for m in regions]
    marks: List[Dict[str, Any]] = []
    notes: List[str] = []
    for action, thing in things:
        scored = []
        for n, jpg in enumerate(cuts):
            d = brain.yes_no("backdrop.region", f"{thing}:{n}", "This is one object cut out of a photograph; what surrounded it has been faded to grey.",
                             f"Is this object {thing}?", images=[jpg], language="en") if jpg else None
            scored.append((d.p_yes() if d else 0.0, n))
        scored.sort(reverse=True)
        if not scored or scored[0][0] < SAY_YES:
            notes.append(f"«{thing}» was not found in the picture" + (f" (the nearest guess scored {scored[0][0]:.0%})." if scored else "."))
            continue
        best = regions[scored[0][1]]
        mask = best.copy()
        # Other regions the model also calls this thing are joined on when they are another outline of the same thing: mostly
        # inside the best one or it inside them, and not several times its size (that would be the thing plus the wall).
        for p, n in scored[1:]:
            other = regions[n]
            shared = float((other * best).sum()) / max(1.0, min(float(other.sum()), float(best.sum())))
            if p >= SAY_YES and shared >= 0.5 and float(other.sum()) <= 3.0 * float(best.sum()):
                mask = np.maximum(mask, other)
        marks.append({"mode": action, "label": thing, "mask": mask})
    return marks, notes


def _show(sess: Dict[str, Any], marks: List[Dict[str, Any]], picture: Optional[Path], blur: float) -> Dict[str, Path]:
    """Write the two pictures the window shows: the frame as filmed, and the frame with the background replaced as the marks now
    stand (over the chosen background, or over a flat grey-green when none is chosen yet)."""
    import cv2

    frame, scene = sess["frame"], backdrop.with_tweaks(sess["scene"], marks)
    h, w = frame.shape[:2]
    if picture:
        background = backdrop.fit_background(picture, w, h, blur)
    else:
        background = np.full((h, w, 3), (128, 150, 118), np.uint8)
    scene, background = backdrop.follow(frame, scene, background)
    shown = backdrop.compose(frame, backdrop.matte(frame, scene), scene, background)
    folder = backdrop.CACHE / "tune" / sess["key"]
    folder.mkdir(parents=True, exist_ok=True)
    k = 720.0 / w
    size = (720, round(h * k))
    cv2.imwrite(str(folder / "preview.jpg"), cv2.resize(shown, size, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not (folder / "frame.jpg").is_file():
        cv2.imwrite(str(folder / "frame.jpg"), cv2.resize(frame, size, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"preview": folder / "preview.jpg", "frame": folder / "frame.jpg"}


def act(video: Path, action: str, *, backdrop_id: str = "", blur: float = backdrop.BLUR, mode: str = "keep", x: float = 0.0, y: float = 0.0,
        x2: Optional[float] = None, y2: Optional[float] = None, text: str = "", language: str = "fa") -> Dict[str, Any]:
    """One step in the tune window (see the module text). Always answers with the whole state, so the window only ever shows what
    the server holds: the marks, the two pictures and anything worth telling the user."""
    sess = session(video)
    if not sess.get("ok"):
        return {"ok": False, "why": sess.get("why", ""), "marks": [], "notes": []}
    marks = backdrop.load_tweaks(video)
    notes: List[str] = []
    mode = mode if mode in ("keep", "remove") else "keep"
    if action == "click":
        mask = region_at(sess, x, y)
        if mask is None:
            notes.append("Nothing was recognised there. Click nearer the middle of the thing.")
        else:
            marks.append({"mode": mode, "label": "clicked", "mask": mask})
    elif action == "box" and x2 is not None and y2 is not None:
        x0, x1, y0, y1 = min(x, x2), max(x, x2), min(y, y2), max(y, y2)
        mask = region_at(sess, (x0 + x1) / 2, (y0 + y1) / 2)
        h, w = sess["frame"].shape[0] // 2, sess["frame"].shape[1] // 2
        box = np.zeros((h, w), np.float32)
        box[int(y0 * h):max(int(y0 * h) + 1, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 1, int(x1 * w))] = 1.0
        # What the model outlines inside the box; when it finds nothing there, the box itself is the mark.
        inside = mask * box if mask is not None and float((mask * box).sum()) > 0.15 * float(box.sum()) else box
        marks.append({"mode": mode, "label": "boxed", "mask": inside})
    elif action == "text" and text.strip():
        found, notes = find_described(sess, text, language)
        marks += found
    elif action == "undo" and marks:
        marks.pop()
    elif action == "reset":
        marks = []
    if action in ("click", "box", "text", "undo", "reset"):
        backdrop.save_tweaks(video, marks)
    shown = _show(sess, marks, backdrop.find(backdrop_id), blur)
    return {"ok": True, "why": "", "marks": [{"mode": m["mode"], "label": m.get("label", "")} for m in marks], "notes": notes, **shown}


def try_on(video: Path, blur: float = backdrop.BLUR) -> Dict[str, Any]:
    """The presenter of `video` in front of every background of the library: `{ok, why, items: [{id, name, path}]}`.

    The frame is cut out once (with the user's marks) and laid over each background, so trying ten backgrounds costs little more
    than trying one. The pictures are kept per video in the cache."""
    import cv2

    sess = session(video)
    if not sess.get("ok"):
        return {"ok": False, "why": sess.get("why", ""), "items": []}
    frame, scene = sess["frame"], backdrop.with_tweaks(sess["scene"], backdrop.load_tweaks(video))
    scene = backdrop.follow(frame, scene)[0]        # a hand-held video: the scene as it lies in this frame
    keep = backdrop.matte(frame, scene)
    folder = backdrop.CACHE / "tryon" / sess["key"]
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for item in backdrop.library():
        shown = backdrop.compose(frame, keep, scene, backdrop.fit_background(Path(item["path"]), scene["width"], scene["height"], blur))
        out = folder / f"{item['id']}.jpg"
        cv2.imwrite(str(out), cv2.resize(shown, (540, round(shown.shape[0] * 540 / shown.shape[1])), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
        items.append({"id": item["id"], "name": item["name"], "path": str(out)})
    return {"ok": True, "why": "", "items": items}


def relit(video: Path, mode: str, light: Optional[Dict[str, Any]] = None, backdrop_id: str = "", blur: float = backdrop.BLUR) -> Dict[str, Any]:
    """One frame of the video as Relight would leave it: `{ok, why, light, reasons, preview: Path}`.

    `mode` "auto" measures the video and chooses the settings (they come back in `light`, with the reasons, so the window can
    show them on its sliders); "custom" uses `light` as given. The frame is shown over the chosen background when there is one,
    because the light is laid on top of it in the finished video too. A video whose camera moves is still relit (only the
    presenter is found in it), but cannot be shown over another background."""
    import cv2

    from . import relight

    sess = session(video)
    if not sess.get("ok"):
        # `session` refuses a moving camera; relighting does not need the scene to hold still, so look again without that demand.
        scene = backdrop.study(video)
        if "camera moves" not in scene.get("why", ""):
            return {"ok": False, "why": sess.get("why", ""), "light": None, "reasons": []}
        scene = backdrop.person_only(scene)
        frame = backdrop._grab(video, scene["duration"] * 0.4, scene["width"], scene["height"])
        if frame is None:
            return {"ok": False, "why": "the video could not be read", "light": None, "reasons": []}
        key, picture = backdrop.video_key(video), None
    else:
        scene, frame, key = backdrop.with_tweaks(sess["scene"], backdrop.load_tweaks(video)), sess["frame"], sess["key"]
        picture = backdrop.find(backdrop_id)
    h, w = frame.shape[:2]
    background = backdrop.fit_background(picture, w, h, blur) if picture else None
    here = backdrop.follow(frame, scene)[0]
    keep = backdrop.matte(frame, here)
    shown = backdrop.compose(frame, keep, here, background) if background is not None else frame
    reasons: List[str] = []
    if mode == "auto":
        chosen, reasons = backdrop.choose_light(video, scene, background)
    else:
        chosen = relight.clean(light)
    lit = relight.apply(shown, keep, chosen)
    folder = backdrop.CACHE / "tune" / key
    folder.mkdir(parents=True, exist_ok=True)
    size = (720, round(h * 720.0 / w))
    cv2.imwrite(str(folder / "relight.jpg"), cv2.resize(lit, size, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(folder / "unlit.jpg"), cv2.resize(shown, size, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"ok": True, "why": "", "light": chosen, "reasons": reasons, "preview": folder / "relight.jpg"}
