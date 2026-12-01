"""A new room behind the presenter: the wall (and what hangs on it) is replaced by a picture, everything in front of it stays.

What stays is the presenter AND the still things of the scene: the chair, the table, what lies on it. Two models that are
already installed (models/ai/subject) decide that, each doing the part it is good at:

    the person      MODNet, a portrait matting model: fast enough to run on every frame, soft edges around a scarf or hair.
                    It knows nothing about furniture.
    the still things  RMBG 1.4, a "what is the subject of this picture" model: it marks the chair, the table and the flowers
                    together with the person, but takes half a second a frame.

The camera stands still in these recordings, so the slow model looks at sixteen frames spread over the video once
(`study`). What it calls foreground in all of them is the scene's still layer, decided once for the whole video. Every frame
then needs only the fast model: a pixel is kept when the person is on it now, or when it belongs to the still layer. The one
exception: where the presenter usually sits, a piece of the still layer is let go while that spot plainly shows the bare wall
(they leaned away). The fast model's answer is steadied with the frames either side (`steady`), because it looks at each frame
alone and sometimes drops part of an arm for one frame.

Soft edges carry the old wall's colour (a white rim on a dark library). `study` therefore also builds a "plate": the wall as
it looks with nobody in front of it, blurred, with the never-seen part filled in. In the edge band the wall's share is taken
out of the pixel before the new background is mixed in.

`study` refuses a video it cannot do well, and `replace` then leaves the video alone: no person found, or a camera that moves
(the still layer would be in the wrong place).

    scene = study(video)            # None-like when refused: scene["ok"] is False and scene["why"] says why
    replace(video, picture, out)    # writes `out` (same size, rate and sound), returns a report
"""
from __future__ import annotations

import subprocess
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import hwenc
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "ai" / "subject"
LIBRARY = ROOT / "backdrops"                 # the pictures offered as backgrounds (one PNG or JPEG each)

SAMPLES = 16                # frames the slow model looks at
PERSON_SIZE = 736           # longer side, in pixels, of the picture the person model sees (a multiple of 32)
EDGE_LO, EDGE_HI = 0.33, 0.83   # a matte value below LO is background, above HI is the thing itself: tightens the soft rim both models leave
WALL_LO, WALL_HI = 10.0, 26.0   # grey levels (the worst of the three colours) a spot may differ from the wall plate and still count as bare wall
SAME_LO, SAME_HI = 14.0, 36.0   # grey levels a still-layer pixel may differ from its usual look: under LO it is the thing, over HI it is not
BLUR = 1.6                  # how far out of focus the new background is drawn (see fit_background): the presenter is what is sharp
STILL_LIMIT = 5.0           # mean grey-level change of the wall between samples (brightness evened out) above which the camera is taken to be moving
WORKERS = 10                # frames worked on at once (more than this gains nothing: the person model is limited by memory speed, not by cores)
STUDY_WORKERS = 4           # sample frames the two models look at at once while the scene is studied
# The encoder used when the graphics card is not to be touched (see `replace`, `card`). Measured against the card's encoder at
# its setting here (cq 17) on a relit, re-roomed clip: this is the same closeness to the unencoded frames (48 dB), at about the same speed.
X264_PRESET, X264_CRF = "veryfast", "9"

Progress = Optional[Callable[[float, str], None]]

PERSON = "modnet_fp16.onnx"
CARD_MB = 1024              # the most video memory the person model may take
CARD_TURNS = 2              # frames in the person model at once when it is on the card (more only queue up inside the driver)
CARD_AWAY = 30.0            # seconds the person model stays off the card after it was asked to leave it

_sessions: Dict[str, Any] = {}
_lock = threading.Lock()
# The person model on the graphics card (see `_card_session`). onnxruntime keeps a set of CUDA handles (some 80 MB of video
# memory) for every thread that ever runs a model on the card: asked from the ten or more threads that work on frames, the
# model took 2.5 GB instead of 1.1. So the card is only ever spoken to from these few threads, and the frame threads hand
# their frame over and wait.
_card: Dict[str, Any] = {"session": None, "refused": False, "away_until": 0.0, "running": 0, "guest": False}
_card_free = threading.Condition(_lock)
_card_pool = ThreadPoolExecutor(CARD_TURNS, thread_name_prefix="person-on-card")


def available() -> bool:
    """Are both models on disk? (They are part of the "subject" tools; nothing is downloaded here.)"""
    return (MODELS / PERSON).is_file() and (MODELS / "rmbg14_int8.onnx").is_file()


def _session(name: str, threads: int) -> Any:
    """The loaded model `name` on the processor, with `threads` threads (made once, then shared by every thread)."""
    with _lock:
        if name not in _sessions:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.intra_op_num_threads = threads
            _sessions[name] = ort.InferenceSession(str(MODELS / name), so, providers=["CPUExecutionProvider"])
        return _sessions[name]


def _card_session() -> Any:
    """The person model on the graphics card, or None when it should run on the processor right now.

    On the card it is three to four times faster (50 frames a second against 15), but it is a guest there: it takes a gigabyte
    of video memory and a share of the card's time, and the chat, image and music models need both more than it does. So it
    goes on the card only while none of those engines is running (ai/runtimes.py), and when one of them is about to start
    it is told to leave (`leave_card`, called from runtimes.free_gpu) and stays away for CARD_AWAY seconds. A video that is
    being worked on simply carries on with the processor. None also when onnxruntime has no CUDA build here, or the card
    refused the model once (`refused`: not tried again until the program is restarted)."""
    import time

    from ai import runtimes

    with _lock:
        if _card["session"] is not None:
            return _card["session"]
        if _card["refused"] or time.time() < _card["away_until"]:
            return None
        if not _card["guest"]:
            runtimes.card_guests.append(leave_card)
            _card["guest"] = True
        if runtimes.card_in_use():
            _card["away_until"] = time.time() + 2.0        # asked for every frame: look again in a moment, not at once
            return None
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("onnxruntime has no CUDA build")
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()      # the CUDA and cuDNN libraries that came with onnxruntime-gpu (site-packages/nvidia)
            so = ort.SessionOptions()
            so.log_severity_level = 3
            # Memory is taken only as it is needed, never more than CARD_MB for the model's own numbers, and the search for the
            # fastest convolution gets no extra memory to try things in.
            made = ort.InferenceSession(str(MODELS / PERSON), so, providers=[
                ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested", "gpu_mem_limit": CARD_MB * 1024 * 1024,
                                           "cudnn_conv_algo_search": "HEURISTIC", "cudnn_conv_use_max_workspace": "0"}), "CPUExecutionProvider"])
            if made.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("the card did not take the model")
            _card["session"] = made
        except Exception:  # noqa: BLE001 - no CUDA build, no driver, no room, a library missing: the processor does it
            _card["refused"] = True
        return _card["session"]


def leave_card(away: float = CARD_AWAY) -> None:
    """Take the person model off the graphics card and keep it off for `away` seconds; returns once no frame is in it any
    more, so the memory is really free. Safe to call when it is not on the card."""
    import gc
    import time

    with _card_free:
        had = _card["session"] is not None or _card["running"] > 0
        _card["session"] = None
        _card["away_until"] = max(_card["away_until"], time.time() + away)
        if had:
            _card_free.wait_for(lambda: _card["running"] == 0, timeout=30)
    if had:
        gc.collect()


def return_to_card() -> None:
    """Let the person model go back on the card at once (for a caller that has just emptied the card for this very work)."""
    with _lock:
        _card["away_until"] = 0.0


def on_card() -> bool:
    """Is the person model on the graphics card right now?"""
    return _card["session"] is not None


def release() -> None:
    """Forget the loaded models (a few hundred MB of ordinary memory, and the person model's share of the card)."""
    leave_card(0.0)
    with _lock:
        _sessions.clear()


def _person_shape(width: int, height: int) -> Tuple[int, int]:
    """(w, h) the person model is given: the frame's shape with the longer side at PERSON_SIZE, both multiples of 32."""
    k = PERSON_SIZE / max(width, height)
    return max(32, int(round(width * k / 32)) * 32), max(32, int(round(height * k / 32)) * 32)


def person_matte(bgr: np.ndarray) -> np.ndarray:
    """How much of each pixel is the presenter (0..1), at the model's small size."""
    import cv2

    h, w = bgr.shape[:2]
    x = cv2.resize(bgr, _person_shape(w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
    feed = {"input": x.transpose(2, 0, 1)[None]}
    if _card_session() is not None:
        def on_the_card() -> Optional[np.ndarray]:
            # Claim the current session on the worker, so a queued frame can't restart work after leave_card clears it.
            with _card_free:
                session = _card["session"]
                if session is None:
                    return None
                _card["running"] += 1
            try:
                return session.run(None, feed)[0][0, 0].astype(np.float32)
            finally:
                del session
                with _card_free:
                    _card["running"] -= 1
                    _card_free.notify_all()

        try:
            matte = _card_pool.submit(on_the_card).result()
            if matte is not None:
                return matte
        except Exception:  # noqa: BLE001 - the card ran out of memory or was lost in the middle of a video: the processor finishes it
            with _lock:
                _card["refused"] = True
            leave_card()
    return _session(PERSON, 4).run(None, feed)[0][0, 0].astype(np.float32)


def subject_matte(bgr: np.ndarray) -> np.ndarray:
    """How much of each pixel is "the subject of the picture" (person, furniture, things on the table), 1024 x 1024."""
    import cv2

    x = cv2.resize(bgr, (1024, 1024), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0 - 0.5
    return np.squeeze(_session("rmbg14_int8.onnx", 16).run(None, {"input": x.transpose(2, 0, 1)[None]})[0]).astype(np.float32)


def guided(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """He's guided filter: `src` smoothed so that its edges fall on the edges of `guide` (both float32, 0..1, same size).

    A matte made at a quarter of the frame's size has soft, slightly misplaced edges; filtered with the frame's own grey
    picture as the guide, the edge moves onto the real outline of the shoulder or scarf."""
    import cv2

    box = lambda a: cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1))  # noqa: E731
    mi, mp = box(guide), box(src)
    a = (box(guide * src) - mi * mp) / (box(guide * guide) - mi * mi + eps)
    b = mp - a * mi
    return box(a) * guide + box(b)


def probe(video: Path) -> Dict[str, Any]:
    """Width, height, frame rate and length of the video's picture as it is shown: a phone recording stored sideways with a
    "turn me" flag counts with its sides swapped, the way ffmpeg hands its frames over."""
    from editor import probe_media

    try:
        info = probe_media(video)
    except (subprocess.SubprocessError, ValueError, OSError):
        return {"width": 0, "height": 0, "fps": 30.0, "duration": 0.0}
    return {"width": int(info["width"]), "height": int(info["height"]), "fps": float(info["fps"]) if 1 <= info["fps"] <= 120 else 30.0, "duration": float(info["duration"])}


def _grab(video: Path, t: float, width: int, height: int, look: str = "") -> Optional[np.ndarray]:
    """The frame at second `t` (uint8 BGR), with the ffmpeg filters `look` on it when given; None when it cannot be read."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t):.2f}", "-i", str(video), *(["-vf", look] if look else []), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, timeout=60).stdout
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3) if len(raw) == width * height * 3 else None


def study(video: Path, frames: Optional[List[np.ndarray]] = None, progress: Progress = None, span: Optional[Tuple[float, float]] = None,
          look: str = "") -> Dict[str, Any]:
    """Look at the whole video once. Returns `{ok, why, width, height, fps, still, usual, plate, ...}`.

        still   float32 H x W, 0..1: the scene's still layer (chair, table, what lies on it)
        usual   uint8 quarter-size picture: how the frame usually looks (the median of the samples), to tell whether a
                still-layer pixel shows its usual thing right now
        plate   float32 H x W x 3: the wall with nobody in front of it, blurred (for taking its colour out of soft edges)
        sure    bool quarter-size: where the bare wall is in every sample; `level` is its grey level. Together they tell how
                much brighter or darker than usual a frame was exposed (`exposure`)

    `frames` lets a test hand in its own sample frames instead of reading a file. `span` (start, end in seconds) is the part
    of the video that will be shown: only it is sampled, so the seconds before and after it, where the presenter leans in to
    start and stop the camera and fills the frame, do not spoil what "usual" means. `look` is the ffmpeg filter chain the
    frames will be read through when the video is changed (`replace`): the samples are read through it too, so the scene is
    studied in the colours it will be worked on in.

    The samples are read, and looked at by the two models, several at a time: none of them depends on another."""
    import cv2

    info = probe(video) if frames is None else {"width": frames[0].shape[1], "height": frames[0].shape[0], "fps": 30.0, "duration": 0.0}
    w, h = info["width"], info["height"]
    out: Dict[str, Any] = {"ok": False, "why": "", **info}
    if frames is None:
        if not w or not h or info["duration"] < 1.0:
            return {**out, "why": "the video could not be read"}
        a, b = _span(span, info["duration"])
        times = np.linspace(a + min(1.0, (b - a) * 0.05), b - min(1.0, (b - a) * 0.05), SAMPLES)
        with ThreadPoolExecutor(8) as pool:
            frames = [f for f in pool.map(lambda t: _grab(video, float(t), w, h, look), times) if f is not None]
    if len(frames) < 4:
        return {**out, "why": "too few frames could be read"}
    persons, subjects = [], []
    with ThreadPoolExecutor(STUDY_WORKERS) as pool:
        looks = [pool.submit(lambda f=f: (cv2.resize(person_matte(f), (w, h)), cv2.resize(subject_matte(f), (w, h)))) for f in frames]
        for n, answer in enumerate(looks):
            person, subject = answer.result()
            persons.append(person)
            subjects.append(subject)
            if progress:
                progress((n + 1) / len(frames), "studying the scene")
    if float(np.mean([p.mean() for p in persons])) < 0.03:
        return {**out, "why": "no person was found in the picture"}

    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(9, w // 26) | 1, max(9, w // 26) | 1))

    def measure(frames: List[np.ndarray], persons: List[np.ndarray], subjects: List[np.ndarray]) -> Optional[Tuple[Any, ...]]:
        # What is surely wall: far from the person and from every "subject" pixel, in each sample.
        wall = [1.0 - np.maximum(cv2.dilate(p, grow), cv2.dilate(s, grow)) for p, s in zip(persons, subjects)]
        always_wall = np.min(wall, axis=0) > 0.9
        if float(always_wall.mean()) < 0.03:
            return None
        # A phone re-sets its exposure while it films: the whole picture gets a little brighter or darker and stays so. That
        # is not the camera moving, and it must not make the wall "unlike the wall" either. So every sample is first brought
        # to one brightness (the middle one of the samples, read off the bare wall); `matte` and `compose` do the same for
        # each frame with `sure` and `level`. Only then is movement measured, against the middle picture.
        levels = [float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[always_wall].mean()) for f in frames]
        level = float(np.median(levels))
        frames = [np.clip(f.astype(np.float32) * (level / max(1.0, own)), 0, 255).astype(np.uint8) for f, own in zip(frames, levels)]
        grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
        middle = np.median(np.stack(grey), axis=0)
        return wall, always_wall, levels, level, frames, float(np.median([np.abs(g - middle)[always_wall].mean() for g in grey]))

    got = measure(frames, persons, subjects)
    if got is None:
        return {**out, "why": "there is hardly any background to replace"}
    following = False
    if got[5] > STILL_LIMIT:
        # The picture is not the same from sample to sample: a camera held in the hand, or nudged. If it is the same room seen
        # from a slightly different place each time, the samples can be laid over one another (`_align`), the scene learned
        # from that, and every frame of the video followed the same way (`follow`). Otherwise the video is left alone.
        first_moved = got[5]
        laid = _align(got[4], persons, subjects)
        got = measure(*laid) if laid else None
        if got is None or got[5] > STILL_LIMIT:
            return {**out, "why": "the camera moves in this video", "moved": round(first_moved, 1)}
        frames, persons, subjects = laid
        following = True
    wall, always_wall, levels, level, frames, moved = got

    # The still layer: foreground in every sample but at most one (one bad answer of the model must not punch a hole), closed
    # over small gaps. It holds the furniture AND the place the presenter always sits (the slow model cannot tell them apart).
    still = np.sort(np.stack(subjects), axis=0)[1]
    seal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, w // 50) | 1, max(7, w // 50) | 1))
    still = cv2.morphologyEx(still, cv2.MORPH_CLOSE, seal)
    usual = np.median(np.stack([cv2.resize(f, (w // 4, h // 4), interpolation=cv2.INTER_AREA) for f in frames]), axis=0).astype(np.uint8)

    seen = np.sum(wall, axis=0)
    plate = np.sum([f.astype(np.float32) * m[..., None] for f, m in zip(frames, wall)], axis=0) / np.maximum(seen, 1e-3)[..., None]
    small = cv2.resize(np.clip(plate, 0, 255).astype(np.uint8), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    hole = cv2.resize((seen < 0.5).astype(np.uint8) * 255, (w // 4, h // 4), interpolation=cv2.INTER_NEAREST)
    filled = cv2.GaussianBlur(cv2.inpaint(small, hole, 9, cv2.INPAINT_TELEA), (0, 0), 3)
    # Where a piece of the still layer may be let go again (see `matte`): only where the presenter usually is (so it can be
    # their seat showing wall once they lean away, never the far end of the table), and only where what is usually seen there
    # differs clearly from the wall (where it does not, wall and thing cannot be told apart, and the thing is simply kept).
    zone = cv2.resize(cv2.dilate((np.median(np.stack(persons), axis=0) > 0.5).astype(np.float32), grow), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    unlike = np.abs(usual.astype(np.float32) - filled.astype(np.float32)).mean(axis=2)
    gate = zone * np.clip((unlike - 20.0) / 25.0, 0.0, 1.0)
    sure = cv2.resize(always_wall.astype(np.uint8), (w // 4, h // 4), interpolation=cv2.INTER_NEAREST) > 0
    if following:
        # What a frame is compared with to find where the camera is now: the middle sample, small and grey, and points on
        # its bare wall that are easy to find again (corners of shelves, frames, sockets).
        ref = cv2.cvtColor(cv2.resize(frames[len(frames) // 2], (w // 4, h // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        points = cv2.goodFeaturesToTrack(ref, TRACK_POINTS, 0.01, 6, mask=sure.astype(np.uint8) * 255)
        if points is None or len(points) < TRACK_MIN:
            return {**out, "why": "the camera moves in this video and the wall has too little on it to follow", "moved": round(moved, 1)}
        out = {**out, "following": True, "ref": ref, "track": points}
    return {**out, "ok": True, "still": still, "usual": usual, "gate": gate, "wall": filled, "plate": cv2.resize(filled, (w, h)).astype(np.float32),
            "sure": sure, "level": level, "exposure_swing": round(max(levels) / max(1.0, min(levels)), 2),
            "moved": round(moved, 1), "background_share": round(float(always_wall.mean()), 3), "samples": len(frames)}


TRACK_POINTS, TRACK_MIN = 400, 20      # points looked for on the wall, and the fewest that must be found again in a frame
TRACK_FAR = 0.12                       # a camera further from its usual place than this share of the frame's width is not followed


def _camera(ref: np.ndarray, now: np.ndarray, points: np.ndarray) -> Optional[np.ndarray]:
    """Where the camera is in `now` compared with `ref` (two small grey pictures of the same room): the 2 x 3 matrix that
    takes a place in `ref` to the same place in `now` (a shift, a turn and a zoom; no more is needed for a hand-held
    phone), or None when too few of `points` (places on the wall of `ref`) are found again or they do not agree."""
    import cv2

    found, ok, _ = cv2.calcOpticalFlowPyrLK(ref, now, points, None, winSize=(31, 31), maxLevel=4)
    good = ok.ravel() == 1
    if int(good.sum()) < TRACK_MIN:
        return None
    m, agree = cv2.estimateAffinePartial2D(points[good], found[good], method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if m is None or int(agree.sum()) < max(TRACK_MIN * 0.6, 0.4 * good.sum()) or max(abs(m[0, 2]), abs(m[1, 2])) > TRACK_FAR * ref.shape[1]:
        return None
    return m


def _full(m: np.ndarray) -> np.ndarray:
    """A camera matrix found on quarter-size pictures, for the full-size ones (only the shift scales)."""
    big = m.copy()
    big[:, 2] *= 4.0
    return big


def _align(frames: List[np.ndarray], persons: List[np.ndarray], subjects: List[np.ndarray]) -> Optional[Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]]:
    """The sample frames of a hand-held video (and what the two models said of each) laid over the middle one, as if the
    camera had stood where it stood then. A sample whose place cannot be found is left out; None when fewer than half are left."""
    import cv2

    h, w = frames[0].shape[:2]
    small = [cv2.cvtColor(cv2.resize(f, (w // 4, h // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for f in frames]
    mid = len(frames) // 2
    busy = cv2.dilate(np.maximum(persons[mid], subjects[mid]), np.ones((max(9, w // 26) | 1,) * 2, np.uint8))
    free = (cv2.resize(busy, (w // 4, h // 4), interpolation=cv2.INTER_AREA) < 0.1).astype(np.uint8) * 255
    points = cv2.goodFeaturesToTrack(small[mid], TRACK_POINTS, 0.01, 6, mask=free)
    if points is None or len(points) < TRACK_MIN:
        return None
    back = lambda a, m: cv2.warpAffine(a, _full(m), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)  # noqa: E731
    out: Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]] = ([], [], [])
    for k, frame in enumerate(frames):
        m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) if k == mid else _camera(small[mid], small[k], points)
        if m is None:
            continue
        for kept, picture in zip(out, (frame, persons[k], subjects[k])):
            kept.append(back(picture, m))
    return out if len(out[0]) >= max(4, len(frames) // 2) else None


def follow(frame: np.ndarray, scene: Dict[str, Any], background: Optional[np.ndarray] = None) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    """The scene and the new background as they lie in THIS frame of a hand-held video: `(scene, background)` to hand to
    `matte` and `compose`. For a video filmed from a stand both come back untouched.

    Where the camera is now is read off the wall (`_camera`); the still layer, the wall's usual look and the new background
    are moved by the same amount, so the table stays cut out where the table is and the new room moves with the camera, as
    a real room would. A frame whose place cannot be found uses the last place that was."""
    if not scene.get("following"):
        return scene, background
    import cv2

    h, w = frame.shape[:2]
    small = (w // 4, h // 4)
    now = cv2.cvtColor(cv2.resize(frame, small, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gain = exposure(frame, scene)       # read at the usual place: near enough to bring the frame to the reference's brightness
    m = _camera(scene["ref"], now if abs(gain - 1.0) < 0.02 else np.clip(now.astype(np.float32) / gain, 0, 255).astype(np.uint8), scene["track"])
    if m is None:
        m = scene.get("last_place")
        if m is None:
            return {**scene, "following": False}, background
    else:
        scene["last_place"] = m
    big = _full(m)
    q = lambda a, flags=cv2.INTER_LINEAR: cv2.warpAffine(a, m, small, flags=flags, borderMode=cv2.BORDER_REPLICATE)  # noqa: E731
    f = lambda a: cv2.warpAffine(a, big, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # noqa: E731
    wall = q(scene["wall"])
    here = {**scene, "following": False, "still": f(scene["still"]), "usual": q(scene["usual"]), "gate": q(scene["gate"]), "wall": wall,
            "sure": q(scene["sure"].astype(np.uint8), cv2.INTER_NEAREST) > 0, "plate": cv2.resize(wall, (w, h)).astype(np.float32),
            "remove": f(scene["remove"]) if scene.get("remove") is not None else None}
    moved = cv2.warpAffine(background, big, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) if background is not None else None
    return here, moved


def person_only(scene: Dict[str, Any]) -> Dict[str, Any]:
    """A stand-in for a scene `study` refused because the camera moves: no still layer, no wall plate, only the presenter as
    the portrait model finds them in each frame. Enough for relighting (which needs to know where the person is), not for
    replacing the background (the chair and the table would go with the wall)."""
    return {**scene, "ok": True, "why": "", "still": None, "usual": None, "plate": None, "person_only": True}


def exposure(frame: np.ndarray, scene: Dict[str, Any]) -> float:
    """How much brighter (above 1) or darker than the studied scene this frame was exposed, read off the bare wall.
    1.0 for a scene that has no wall to read (`person_only`) or when the wall is hidden."""
    sure = scene.get("sure")
    if sure is None:
        return 1.0
    h, w = sure.shape
    small = frame[:: max(1, frame.shape[0] // h), :: max(1, frame.shape[1] // w)][:h, :w]
    if small.shape[:2] != (h, w):
        return 1.0
    wall = small[sure]
    if wall.size < 300:
        return 1.0
    grey = float((wall.astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)).mean())
    return float(np.clip(grey / max(1.0, scene["level"]), 0.5, 2.0))


def _usual_light(quarter: np.ndarray, gain: float) -> np.ndarray:
    """A quarter-size frame brought to the brightness the scene was studied at."""
    return quarter if abs(gain - 1.0) < 0.02 else np.clip(quarter.astype(np.float32) / gain, 0, 255).astype(np.uint8)


def matte(frame: np.ndarray, scene: Dict[str, Any], person: Optional[np.ndarray] = None) -> np.ndarray:
    """What to keep of this frame (float32 H x W, 0..1): the presenter now, plus the scene's still layer.

    `person` is the portrait model's answer for this frame at its own small size, when the caller already has it (`replace`
    steadies it over neighbouring frames first); without it the model is asked here.

    `scene["remove"]` (set by `with_tweaks` when the user marked things to take out) switches the presenter's matte off inside
    the marked area for as long as the area looks the way it usually does: the portrait model often counts a box or a vase on
    the table as part of the person, and that is how such a thing is let go while a hand that passes in front of it is kept."""
    import cv2

    h, w = frame.shape[:2]
    half = (w // 2, h // 2)
    guide = cv2.cvtColor(cv2.resize(frame, half, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    raw = person if person is not None else person_matte(frame)
    person = cv2.resize(np.clip(guided(guide, cv2.resize(raw, half), 4, 1e-4), 0.0, 1.0), (w, h))
    if scene.get("still") is None:           # a scene with no still layer (see `person_only`): the presenter is all there is to keep
        keep = person
    else:
        gain = exposure(frame, scene)
        if scene.get("remove") is not None:
            quarter = _usual_light(cv2.resize(frame, (w // 4, h // 4), interpolation=cv2.INTER_AREA), gain)
            off = cv2.blur(cv2.absdiff(quarter, scene["usual"]).astype(np.float32).mean(axis=2), (3, 3))
            same = cv2.resize(1.0 - np.clip((off - SAME_LO) / (SAME_HI - SAME_LO), 0.0, 1.0), (w, h))
            person = person * (1.0 - scene["remove"] * same)
        still = scene["still"]
        if scene.get("gate") is not None:
            # A piece of the still layer is let go only when that spot now shows the bare wall: within a few grey levels of the
            # wall plate, over an area and not a speck. That is the presenter's own seat after they leaned away. A shadow or a
            # reflection on the table changes how the table looks but does not make it look like the wall, so it stays; the first
            # version let go of anything that "did not look as usual", and the table flickered.
            quarter = _usual_light(cv2.resize(frame, (w // 4, h // 4), interpolation=cv2.INTER_AREA), gain)
            wall_now = 1.0 - np.clip((cv2.absdiff(quarter, scene["wall"]).astype(np.float32).max(axis=2) - WALL_LO) / (WALL_HI - WALL_LO), 0.0, 1.0)
            bare = cv2.morphologyEx(scene["gate"] * wall_now, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            still = still * (1.0 - cv2.resize(bare, (w, h), interpolation=cv2.INTER_LINEAR))
        keep = np.maximum(person, still)
    keep = np.clip((keep - EDGE_LO) / (EDGE_HI - EDGE_LO), 0.0, 1.0)
    return keep * keep * (3.0 - 2.0 * keep)


def steady(before: Optional[np.ndarray], now: np.ndarray, after: Optional[np.ndarray]) -> np.ndarray:
    """The portrait model's answer for a frame, steadied with the frames either side of it: per pixel, the middle of the three.

    The model looks at each frame on its own, and now and then drops part of an arm or adds a blob for a single frame, which
    in a video is a flash of the background. The middle of three throws out any answer that neither neighbour agrees with, and
    leaves real movement alone (something that moves is in two of the three)."""
    if before is None or after is None:
        return now
    return np.maximum(np.minimum(before, now), np.minimum(np.maximum(before, now), after))      # the middle of three, without sorting


# ─────────────────────────────────────────────────────────────
# What the user marked by hand: keep this, take that out
# ─────────────────────────────────────────────────────────────
CACHE = ROOT / "cache" / "backdrops"


def video_key(video: Path) -> str:
    """A name for "this very file" (its name, size and time), under which the pictures made of it (try-on, tune window) are kept:
    a re-encoded or replaced file gets new pictures."""
    try:
        st = video.stat()
        return f"{video.stem.removesuffix('_clean')}_{st.st_size}_{int(st.st_mtime)}"
    except OSError:
        return video.stem


def tweaks_dir(video: Path) -> Path:
    """Where a video's marks live. By name only, with `_clean` dropped: the cleaned copy Auto Edit makes shows the same picture as
    the upload it came from, so marks made on either apply to both."""
    return CACHE / "tweaks" / video.stem.removesuffix("_clean")


def load_tweaks(video: Path) -> List[Dict[str, Any]]:
    """The marks made for this video, oldest first: `[{mode: "keep" | "remove", label, mask}]`, `mask` a float32 picture 0..1
    (any size; it is stretched to the frame). [] when there are none or they cannot be read."""
    import json

    import cv2

    folder = tweaks_dir(video)
    try:
        rows = json.loads((folder / "tweaks.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for row in rows if isinstance(rows, list) else []:
        img = cv2.imread(str(folder / str(row.get("file", ""))), cv2.IMREAD_GRAYSCALE)
        if img is not None and row.get("mode") in ("keep", "remove"):
            out.append({"mode": row["mode"], "label": str(row.get("label", "")), "file": row["file"], "mask": img.astype(np.float32) / 255.0})
    return out


def save_tweaks(video: Path, tweaks: List[Dict[str, Any]]) -> None:
    """Write the marks (each mask as a small PNG) so the next try-on and the Auto Edit job itself use them."""
    import json

    import cv2

    folder = tweaks_dir(video)
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, t in enumerate(tweaks):
        name = f"mark_{n:02d}.png"
        cv2.imwrite(str(folder / name), (np.clip(t["mask"], 0, 1) * 255).astype(np.uint8))
        rows.append({"mode": t["mode"], "label": t.get("label", ""), "file": name})
    tmp = folder / "tweaks.json.tmp"
    tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    tmp.replace(folder / "tweaks.json")


def tweaks_stamp(video: Path) -> str:
    """Changes whenever the marks of this video change (for the cache key of the finished background replacement)."""
    try:
        st = (tweaks_dir(video) / "tweaks.json").stat()
        return f"{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        return ""


def with_tweaks(scene: Dict[str, Any], tweaks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The scene as the user corrected it. The marks are applied in the order they were made, so a later one wins where two
    overlap: "keep" adds its area to the still layer, "remove" takes its area out of it and (see `matte`) out of the presenter."""
    import cv2

    if not tweaks or not scene.get("ok"):
        return scene
    h, w = scene["still"].shape[:2]
    still = scene["still"].copy()
    remove = np.zeros((h, w), np.float32)
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, w // 70) | 1, max(5, w // 70) | 1))
    for t in tweaks:
        m = (cv2.resize(t["mask"], (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.float32)     # in or out: half-in pixels would survive "remove, then keep"
        if t["mode"] == "keep":
            still = np.maximum(still, m)
            remove *= 1.0 - cv2.dilate(m, grow)     # takes back the whole of an earlier "remove" of the same thing, rim included
        else:
            m = cv2.dilate(m, grow)         # a thing's outline is a little soft: without this a thin rim of it would stay behind
            still *= 1.0 - m
            remove = np.maximum(remove, m)
    return {**scene, "still": still, "remove": remove if float(remove.max()) > 0.01 else None}


def compose(frame: np.ndarray, keep: np.ndarray, scene: Dict[str, Any], background: np.ndarray) -> np.ndarray:
    """The frame with `background` (uint8, frame-sized) wherever `keep` is 0.

    Most pixels are entirely one or the other and are copied. Only in the thin band between (a soft edge) the pixel is a mix
    of the thing and the old wall: the wall's share (`plate`) is taken out, and the new background mixed in instead."""
    from . import fastpix

    if fastpix.READY:       # the same arithmetic in one walk over the frame (fastpix.py)
        return fastpix.mix(frame, keep, scene["plate"], background, np.float32(exposure(frame, scene)))
    out = background.copy()
    solid = keep >= 0.995
    out[solid] = frame[solid]
    band = np.flatnonzero((keep > 0.005) & ~solid)
    if band.size:
        a = keep.reshape(-1)[band][:, None]
        px = frame.reshape(-1, 3)[band].astype(np.float32)
        # The wall as this frame was exposed: the plate is at the studied brightness.
        thing = np.clip((px - (1.0 - a) * exposure(frame, scene) * scene["plate"].reshape(-1, 3)[band]) / np.maximum(a, 0.05), 0.0, 255.0)
        out.reshape(-1, 3)[band] = np.clip(a * thing + (1.0 - a) * background.reshape(-1, 3)[band], 0.0, 255.0).astype(np.uint8)
    return out


def fit_background(picture: Path, width: int, height: int, blur: float = BLUR) -> np.ndarray:
    """The background picture, scaled to cover the frame, cropped around its middle and put slightly out of focus.

    A lens focused on a person a metre away does not also hold a wall three metres away sharp; a background as crisp as the
    presenter reads as a cut-out stuck on a poster. `blur` 1.0 is a mild softness (the picture smeared over 1/300 of the
    frame's width), the default a little more, 0 none."""
    import cv2

    img = cv2.imread(str(picture), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"The background picture cannot be read: {picture}")
    ih, iw = img.shape[:2]
    k = max(width / iw, height / ih)
    img = cv2.resize(img, (max(width, int(round(iw * k))), max(height, int(round(ih * k)))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    y, x = (img.shape[0] - height) // 2, (img.shape[1] - width) // 2
    img = img[y:y + height, x:x + width]
    return cv2.GaussianBlur(img, (0, 0), blur * width / 300.0) if blur > 0 else img


def choose_light(video: Path, scene: Dict[str, Any], background: Optional[np.ndarray], span: Optional[Tuple[float, float]] = None,
                 look: str = "") -> Tuple[Dict[str, Any], List[str]]:
    """The settings "Relight: automatic" uses for this video (relight.auto), measured on five frames spread over it (over `span`
    when only a part of it is shown). The face is
    found with the pose model the framing step already uses; where it finds none, the top of the cut-out stands in."""
    from . import relight

    frames, keeps, faces, scenes, rooms = [], [], [], [], []
    a, b = _span(span, scene["duration"])
    for t in np.linspace(a + (b - a) * 0.15, a + (b - a) * 0.85, 5):
        frame = _grab(video, float(t), scene["width"], scene["height"], look)
        if frame is None:
            continue
        frames.append(frame)
        here, behind = follow(frame, scene, background)
        scenes.append(here)
        rooms.append(behind)
        keeps.append(matte(frame, here))
        try:
            from . import framing

            seen = framing.presenter_in(frame[:, :, ::-1])
            faces.append((seen["fx"], seen["fy"], 0.26 * seen["bh"] * scene["height"] / scene["width"]) if seen else None)
        except Exception:
            faces.append(None)
    light, why = relight.auto(relight.measure(frames, keeps, faces), relight.room_light(background))
    # What was chosen is tried on these very frames (over the new background when there is one, as in the finished video) and
    # turned down until the presenter is neither much brighter nor washed out.
    shown = [compose(f, k, here, behind) if behind is not None else f for f, k, here, behind in zip(frames, keeps, scenes, rooms)]
    light, kept = relight.tame(light, shown, keeps)
    if kept < 0.99:
        why.append(f"That was more than this picture takes without washing out, so the brightening is used at {kept:.0%} strength.")
    return light, why


def _span(span: Optional[Tuple[float, float]], duration: float) -> Tuple[float, float]:
    """`span` kept inside the video; the whole video when there is none or it is shorter than a second."""
    if span:
        a, b = max(0.0, float(span[0])), min(float(duration), float(span[1]))
        if b - a >= 1.0:
            return a, b
    return 0.0, float(duration)


def replace(video: Path, picture: Optional[Path], out_path: Path, *, blur: float = BLUR, marks_of: Optional[Path] = None, light: Any = None,
            span: Optional[Tuple[float, float]] = None, work: Optional[Tuple[float, float]] = None, card: bool = True, look: str = "",
            progress: Progress = None, cancel: Callable[[], None] = lambda: None) -> Dict[str, Any]:
    """Write `out_path`: `video` with its background replaced by `picture` and/or the presenter relit. Same size, frame rate
    and sound.

    `picture` None keeps the room. `light` is None (leave the light alone), "auto" (choose it: `choose_light`) or a dict of
    relight settings. `marks_of` is the video whose hand-made marks apply (the one the user opened when making them); by default
    `video` itself. `span` (start, end in seconds) is the part of the video the edit shows: the scene is studied there only,
    and frames outside it are copied through as they are (the file keeps its length, so every time in the edit still fits),
    which costs nothing and keeps the moments the edit throws away from being worked on at all. `work` (start, end) is a wider
    part to change than the one that is studied: the seconds just outside the edit get the new room and light too, from
    what was learned inside it, so the start and the end can be moved out in Review without the old room coming back.

    `look` is a chain of ffmpeg filters every frame is read through first (the colour and sharpness fix of ai/improve.py):
    the picture is then improved and given its new room in one pass and one encode instead of two. `card` False keeps the
    encoder off the graphics card (libx264 on the processor, at a setting measured to lose no more than the card's encoder
    does): for when other models have the card and its memory at the same time.

    Returns `{ok, why, frames, seconds_per_frame, light, ...}`; when `ok` is False nothing was written and the caller keeps the
    video it had (`encoder_failed` is set when that was the encoder's doing and says nothing about the video itself). Frames are read from one ffmpeg, worked on by a few threads (the models release Python's lock while they
    run) and handed, in order, to a second ffmpeg that encodes them and copies the sound across."""
    import time

    from . import relight

    say = lambda f, m: progress and progress(f, m)  # noqa: E731
    scene = study(video, progress=lambda f, m: say(0.12 * f, m), span=span, look=look)
    report = {k: scene.get(k) for k in ("ok", "why", "moved", "background_share", "samples", "following")}
    if not scene["ok"] and picture is None and light and "camera moves" in scene.get("why", ""):
        scene = person_only(scene)          # relighting alone does not need the scene to hold still
        report.update(ok=True, why="", person_only=True)
    if not scene["ok"]:
        return report
    marks = load_tweaks(marks_of or video) if not scene.get("person_only") else []
    scene = with_tweaks(scene, marks)
    report["marks"] = len(marks)
    w, h, fps = scene["width"], scene["height"], scene["fps"]
    background = fit_background(picture, w, h, blur) if picture else None
    if light == "auto":
        light, report["light_why"] = choose_light(video, scene, background, span, look)
    light = relight.clean(light) if isinstance(light, dict) else None
    if light is not None and relight.is_neutral(light):
        light = None
    report["light"] = light
    if background is None and light is None:
        return {**report, "ok": False, "why": "there was nothing to change"}
    total = max(1, int(round(scene["duration"] * fps)))
    first, last = (int(round(t * fps)) for t in _span(work or span, scene["duration"]))          # frames first..last-1 are worked on
    report["span"] = [round(first / fps, 2), round(last / fps, 2)]
    size = w * h * 3
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reader = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0", *(["-vf", look] if look else []), "-fps_mode", "cfr", "-r", f"{fps:.4f}",
                               "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                              stdout=subprocess.PIPE, bufsize=size)
    nvenc = card and hwenc.has("h264_nvenc")
    enc = ["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "17", "-b:v", "0", "-spatial-aq", "1"] if nvenc else ["-c:v", "libx264", "-preset", X264_PRESET, "-crf", X264_CRF]
    writer = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-", "-i", str(video),
                               "-map", "0:v:0", "-map", "1:a:0?", *enc, "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", "-shortest", str(out_path)],
                              stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def work(frame: np.ndarray, before: Any, now: Any, after: Any) -> bytes:
        # `before`, `now`, `after`: the portrait model's answers for this frame and its neighbours, still being worked out by other
        # threads when this one starts (they were handed in earlier, so they are never waiting behind it).
        here, behind = follow(frame, scene, background)
        keep = matte(frame, here, steady(before.result() if before else None, now.result(), after.result() if after else None))
        shown = compose(frame, keep, here, behind) if behind is not None else frame
        # The light goes on last, over the new room: its "darker background" then dims that room, and its edge light sits on
        # the finished outline.
        return (relight.apply(shown, keep, light) if light is not None else shown).tobytes()

    started, done, read = time.time(), 0, 0
    pending: deque = deque()
    failed = ""
    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            # A frame is finished one step behind the reading: its matte is steadied with the next frame's, so that one has to
            # have been read (and its portrait answer asked for) first.
            held: Optional[Tuple[np.ndarray, Any, Any]] = None      # (frame, its answer, the answer of the frame before it)
            while True:
                raw = reader.stdout.read(size) if reader.stdout else b""
                more = len(raw) == size
                inside = more and first <= read < last
                read += more
                if inside:
                    frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                    answer = pool.submit(person_matte, frame)
                    if held:
                        pending.append(pool.submit(work, held[0], held[2], held[1], answer))
                    held = (frame, answer, held[1] if held else None)
                elif held:
                    pending.append(pool.submit(work, held[0], held[2], held[1], None))
                    held = None
                if more and not inside:
                    same: Future = Future()         # outside the part that is shown: the frame goes through untouched
                    same.set_result(raw)
                    pending.append(same)
                # Hand finished frames on in order; hold at most two per worker in memory (a frame is several MB).
                while pending and (not more or len(pending) >= WORKERS * 2 or pending[0].done()):
                    writer.stdin.write(pending.popleft().result())
                    done += 1
                    if done % 15 == 0:
                        cancel()
                        say(0.12 + 0.88 * min(1.0, done / total), "changing the background" if background is not None else "relighting")
                if not more:
                    break
    except BrokenPipeError:
        failed = "the encoder stopped"
    finally:
        for f in pending:
            f.cancel()
        if writer.stdin:
            try:
                writer.stdin.close()
            except OSError:
                pass
        err = writer.stderr.read().decode("utf-8", "replace") if writer.stderr else ""
        writer.wait()
        reader.kill()
        reader.wait()
    if failed or writer.returncode != 0 or not out_path.is_file() or done == 0:
        out_path.unlink(missing_ok=True)
        return {**report, "ok": False, "encoder_failed": True, "why": failed or ("the video could not be written: " + err[-200:])}
    spent = time.time() - started
    return {**report, "frames": done, "worked": min(done, last) - first, "seconds": round(spent, 1), "seconds_per_frame": round(spent / max(1, min(done, last) - first), 3), "picture": str(picture) if picture else ""}


CHECK_FRAMES = 8
CHECK_NEAR = 16             # a pixel within this many levels of the new background, in every colour, shows the new background


def check(changed: Path, picture: Path, *, blur: float = BLUR, span: Optional[Tuple[float, float]] = None, share: float = 0.0) -> Dict[str, Any]:
    """Look at the finished video again: is the new background really there, all the way through the part that is shown?

    `CHECK_FRAMES` frames spread over `span` (its first and last half second included, where a presenter reaching for the
    camera is most likely to have confused the cut-out) are compared with the background as it was fitted. `share` is how
    much of the frame the study found to be wall; a frame where less than half of that shows the new background still has
    the old room in it. Returns `{checked, bad: [seconds], shown: [share per frame]}`."""
    info = probe(changed)
    w, h = info["width"], info["height"]
    a, b = _span(span, info["duration"])
    background = fit_background(picture, w, h, blur).astype(np.int16)
    times = sorted({round(float(t), 2) for t in [a + 0.2, a + 0.5, *np.linspace(a + 1.0, b - 1.0, max(2, CHECK_FRAMES - 4)), b - 0.5, b - 0.2] if a <= t <= b})
    need = max(0.02, 0.5 * share)
    shown, bad = [], []
    for t in times:
        frame = _grab(changed, t, w, h)
        if frame is None:
            continue
        part = float((np.abs(frame.astype(np.int16) - background).max(axis=2) <= CHECK_NEAR).mean())
        shown.append(round(part, 3))
        if part < need:
            bad.append(t)
    return {"checked": len(shown), "bad": bad, "shown": shown, "need": round(need, 3)}


def library() -> List[Dict[str, str]]:
    """The backgrounds on offer: `[{id, name, path}]`, one per picture in the `backdrops` folder, by name."""
    if not LIBRARY.is_dir():
        return []
    return [{"id": p.stem, "name": p.stem.replace("_", " ").capitalize(), "path": str(p)}
            for p in sorted(LIBRARY.iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]


def find(choice: str) -> Optional[Path]:
    """The picture a job's `backdrop` option names: an id from the library, or a full path to a picture. None for "" or unknown."""
    if not choice:
        return None
    for item in library():
        if item["id"] == choice:
            return Path(item["path"])
    p = Path(choice)
    return p if p.is_absolute() and p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else None

