"""The picture side of Magic Crayons: everything a child can ask for by drawing, done with Qwen-Image 2.1 Turbo.

The child never types, so every request is a picture plus a choice of button, and this module turns it into an edit
instruction for the model. Qwen-Image 2.1 is one model for both making and editing pictures: given a reference image (`-r` on
the command line, `extra_images` on sd-server's `/sdapi/v1/txt2img`) it edits that image the way the prompt says. To *see* the
reference it needs the vision half of its text encoder (`--llm_vision`, the Qwen3-VL-8B projector), which is why `ready()`
checks for that file as well as the turbo model.

Four things a child can do:

    improve  a crayon drawing on blank paper becomes a finished picture in one of four looks (cartoon, storybook, real, clay)
    doodle   crayon marks drawn on top of a picture become real parts of that picture (a sun drawn on a photo becomes a sun)
    remove   scribble over a thing, and it is gone, the background filled in behind it
    move     scribble over a thing, drag it, and it moves there, the hole it left filled in

Scribbles from a five-year-old are rough. For remove and move, SlimSAM (the click-to-outline model BG Replace already ships) is
asked at a few points of the scribble for the outline of the thing under it, so a scribble across a teddy grabs the whole teddy.
When SlimSAM's answer does not cover the scribble or is most of the picture, the scribble alone is used.

For every edit of an existing picture, the model's answer is blended back only inside the changed area (with a soft edge), so the
rest of the picture stays pixel for pixel what it was: an edit model repaints the whole frame and drifts colours slightly.

All pictures are SIZE x SIZE squares (the page crops photos to a square), so the engine's command line never changes and the
loaded server is reused for every request.
"""
from __future__ import annotations

import atexit
import base64
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import httpx
import numpy as np

from ai import catalog, image, runtimes

SIZE = 512                      # the square every picture is painted at: speed over detail, a warm picture takes about 3 s
SIGMAS = "1.0,0.95418,0.845148,0.414568,0.0"     # every other step of the turbo's own 8-step schedule: 3.9 s warm at 512, sharper than 3 steps
CAPTION_MODEL = Path("llm/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf")   # reads the drawing on the processor (2-4 s), see what_is_drawn
CAPTION_MMPROJ = Path("llm/mmproj-gemma-4-E2B-it-qat-F16.gguf")
CAPTION_IDLE = 900.0            # seconds the processor-side reader stays loaded after its last use
MODEL_ID = "qwen-image-2.1-turbo"
VISION = Path("llm/mmproj-Qwen3VL-8B-Instruct-F16.gguf")      # under catalog.MODELS_DIR
MARK = (255, 0, 255)            # BGR magenta: the colour of a hole the model is asked to fill

Progress = Optional[Callable[[str], None]]

LOOKS: Dict[str, str] = {
    "cartoon": "a bright, cheerful 3D animated movie scene with soft lighting, rounded friendly shapes and rich colours",
    "storybook": "a gentle hand-painted watercolour illustration from a children's picture book, soft paper texture",
    "real": "a real, natural photograph with soft daylight and realistic textures",
    "clay": "a cute claymation scene where everything is made of smooth, colourful modelling clay",
}

KIND = "Keep it friendly and suitable for a small child."


class NotReady(RuntimeError):
    """The model files or the engine are missing; the message says which."""


def _entry() -> Dict[str, Any]:
    entry = catalog.get(MODEL_ID)
    if not entry:
        raise NotReady("Qwen-Image 2.1 Turbo is not in the model catalog")
    return entry


def ready() -> Tuple[bool, str]:
    """Can a picture be made right now? (ok, why not)."""
    try:
        files = catalog.paths(_entry())
    except NotReady as e:
        return False, str(e)
    missing = [p.name for p in files.values() if not Path(p).is_file()]
    if missing:
        return False, "missing model files: " + ", ".join(missing)
    if not (catalog.MODELS_DIR / VISION).is_file():
        return False, f"missing the vision file {VISION.name} (needed to edit pictures)"
    if not runtimes.sd_server_bin():
        return False, "the sd-server engine is not built (run scripts/setup_ai_engines.sh)"
    return True, ""


def _key() -> Tuple[str, ...]:
    """The sd-server command line: the studio's own turbo arguments plus the vision projector that lets it read a picture."""
    ok, why = ready()
    if not ok:
        raise NotReady(why)
    args = image._model_args({**_entry(), "sigmas": SIGMAS, "steps": SIGMAS.count(",")}, "", SIZE, SIZE)
    return (runtimes.sd_server_bin() or "", *args, "--llm_vision", str(catalog.MODELS_DIR / VISION))


# ─────────────────────────────────────────────────────────────
# Pictures in and out
# ─────────────────────────────────────────────────────────────
def decode(data: str, *, gray: bool = False) -> np.ndarray:
    """A data URL or plain base64 PNG/JPEG from the page, as a SIZE x SIZE BGR picture (or a 0..1 float mask when `gray`,
    read from the alpha channel when there is one, so a transparent stroke layer works as a mask)."""
    raw = base64.b64decode(data.split(",", 1)[-1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("That picture could not be read")
    if gray:
        if img.ndim == 3 and img.shape[2] == 4:
            m = img[:, :, 3]
        elif img.ndim == 3:
            m = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
        else:
            m = img
        return (cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0 > 0.15).astype(np.float32)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:            # transparent parts become white paper
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * a + 255.0 * (1 - a)).astype(np.uint8)
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def encode(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("could not encode the picture")
    return base64.b64encode(buf.tobytes()).decode()


def _px(fraction: float) -> int:
    """A length given as a share of the picture's side, in pixels, at least 1."""
    return max(1, int(round(SIZE * fraction)))


def _grow(mask: np.ndarray, fraction: float) -> np.ndarray:
    r = _px(fraction)
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


def blend(base: np.ndarray, painted: np.ndarray, region: np.ndarray, soft: float = 0.02) -> np.ndarray:
    """`painted` inside `region` (0..1 mask), `base` everywhere else, with an edge `soft` (share of the side) wide."""
    k = _px(soft) * 2 + 1
    a = cv2.GaussianBlur(region.astype(np.float32), (k, k), 0)[:, :, None]
    return (painted.astype(np.float32) * a + base.astype(np.float32) * (1 - a)).clip(0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────
# What did the scribble mean? (SlimSAM)
# ─────────────────────────────────────────────────────────────
def thing_under(photo: np.ndarray, scribble: np.ndarray) -> np.ndarray:
    """The whole outline of the thing a rough scribble was drawn over (0/1 float mask, SIZE x SIZE).

    SlimSAM gets up to five points from inside the scribble as one prompt and offers three outlines (a part, the thing, the
    thing with its surroundings). The surest one that covers at least half the scribble and less than half the picture wins;
    otherwise the scribble itself is the answer. The scribble is always included, so nothing the child covered is left out."""
    if scribble.sum() < 4:
        return scribble
    try:
        from auto import backdrop_tune as tune
        embed, pos, k = tune._embed(photo)
        ys, xs = np.nonzero(cv2.erode(scribble, np.ones((3, 3), np.uint8)) if scribble.sum() > 400 else scribble)
        if len(xs) == 0:
            ys, xs = np.nonzero(scribble)
        pick = np.random.default_rng(0).choice(len(xs), size=min(5, len(xs)), replace=False)
        pts = (np.stack([xs[pick], ys[pick]], 1).astype(np.float32) * k)[None, None]
        lab = np.ones((1, 1, pts.shape[2]), np.int64)
        iou, masks = tune._sam("decoder").run(None, {"input_points": pts, "input_labels": lab, "image_embeddings": embed,
                                                      "image_positional_embeddings": pos})
        side = round(SIZE * k)
        covered = float(scribble.sum())
        for j in np.argsort(-iou[0, 0]):
            m = cv2.resize(masks[0, 0, j], (1024, 1024), interpolation=cv2.INTER_LINEAR)[:side, :side]
            m = (cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR) > 0).astype(np.float32)
            if iou[0, 0, j] < 0.6 or m.mean() > 0.5:
                continue
            if float((m * scribble).sum()) / covered >= 0.5:
                return np.maximum(m, scribble)
    except Exception:       # noqa: BLE001 - the outline is a nicety: without it the scribble alone still works
        pass
    return scribble


# ─────────────────────────────────────────────────────────────
# Painting
# ─────────────────────────────────────────────────────────────
def paint(prompt: str, reference: np.ndarray, seed: int = -1, strength: float = 0.0) -> np.ndarray:
    """One picture by Qwen-Image 2.1 Turbo on the studio's picture server, SIZE x SIZE.

    strength 0: an edit, `reference` changed the way `prompt` says (the model sees it through the vision projector).
    strength > 0: img2img, `reference` noised that much and painted again from `prompt` alone. Turbo has six noise steps, so
    0.84-0.9 all land on the same one; below 0.8 a crayon drawing comes back still looking like a drawing."""
    seed = seed if seed >= 0 else int(time.time() * 1000) % 2_000_000_000
    body: Dict[str, Any] = {"prompt": prompt, "width": SIZE, "height": SIZE, "seed": seed, "batch_size": 1}
    if strength > 0:
        body.update(init_images=[encode(reference)], denoising_strength=strength)
    else:
        body["extra_images"] = [encode(reference)]
    route = "/sdapi/v1/img2img" if strength > 0 else "/sdapi/v1/txt2img"
    try:
        with runtimes.sd.use(_key()) as base:
            resp = httpx.post(base + route, json=body, timeout=900)
            resp.raise_for_status()
            images = resp.json().get("images") or []
    except NotReady:
        raise
    except Exception as e:
        runtimes.sd.stop()          # a server that failed once is not trusted with the next picture
        raise RuntimeError(f"the picture engine failed: {e}") from e
    if not images:
        raise RuntimeError("the picture engine returned nothing")
    out = cv2.imdecode(np.frombuffer(base64.b64decode(images[0].split(",", 1)[-1]), np.uint8), cv2.IMREAD_COLOR)
    if out is None:
        raise RuntimeError("the picture engine returned an unreadable picture")
    return cv2.resize(out, (SIZE, SIZE), interpolation=cv2.INTER_AREA) if out.shape[:2] != (SIZE, SIZE) else out


class _Reader:
    """A small vision model (Gemma 4 E2B) on the processor only, that says what a drawing shows.

    It runs beside the picture engine instead of taking the card from it: the studio's own chat model would stop the picture
    server, and loading that again costs about 15 s on the next picture, while this answers in 2-4 s and leaves the card alone.
    Started on first use, stopped CAPTION_IDLE seconds after the last one."""

    def __init__(self) -> None:
        self.proc: Optional[subprocess.Popen] = None
        self.port = 0
        self.last = 0.0
        self.lock = threading.Lock()
        threading.Thread(target=self._idle, daemon=True).start()

    def _start(self) -> str:
        if self.proc and self.proc.poll() is None:
            return f"http://127.0.0.1:{self.port}"
        binary = runtimes.llama_server_bin()
        model, proj = catalog.MODELS_DIR / CAPTION_MODEL, catalog.MODELS_DIR / CAPTION_MMPROJ
        if not binary or not model.is_file() or not proj.is_file():
            raise RuntimeError("no drawing reader available")
        self.port = runtimes._free_port()
        env = {**runtimes._child_env(), "CUDA_VISIBLE_DEVICES": ""}
        self.proc = subprocess.Popen([binary, "-m", str(model), "--mmproj", str(proj), "-ngl", "0", "--no-mmproj-offload", "-c", "4096",
                                      "-t", str(max(2, min(8, (os.cpu_count() or 4) // 2))), "--host", "127.0.0.1", "--port", str(self.port),
                                      "--jinja", "--no-webui", "-rea", "off"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, start_new_session=True)
        base = f"http://127.0.0.1:{self.port}"
        for _ in range(120):
            if self.proc.poll() is not None:
                break
            try:
                if httpx.get(base + "/health", timeout=1).status_code == 200:
                    return base
            except Exception:  # noqa: BLE001 - still loading
                pass
            time.sleep(0.5)
        self.stop()
        raise RuntimeError("the drawing reader did not start")

    def ask(self, jpeg: bytes) -> str:
        with self.lock:
            base = self._start()
            self.last = time.time()
        url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
        r = httpx.post(base + "/v1/chat/completions", timeout=60, json={"max_tokens": 80, "temperature": 0.1, "messages": [
            {"role": "system", "content": "Answer with one short plain sentence. No lists, no markdown, no preamble."},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text":
             "A young child drew this. Name each thing as what it is meant to be (not as shapes), with its colour and where it is "
             "(left, right, top, bottom)."}]}]})
        r.raise_for_status()
        self.last = time.time()
        text = r.json()["choices"][0]["message"]["content"]
        return " ".join(text.replace("*", "").split())[:400]

    def warm(self) -> None:
        with self.lock:
            self._start()
            self.last = time.time()

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _idle(self) -> None:
        while True:
            time.sleep(30)
            with self.lock:
                if self.proc and time.time() - self.last > CAPTION_IDLE:
                    self.stop()


reader = _Reader()
atexit.register(reader.stop)


def what_is_drawn(drawing: np.ndarray) -> str:
    """What a child's drawing is meant to show ("a red house on the left, a sun top right"), or "" when it cannot be read.
    Needed because the edit mode copies crayon outlines as outlines instead of reading them."""
    try:
        return reader.ask(cv2.imencode(".jpg", cv2.resize(drawing, (384, 384)))[1].tobytes())
    except Exception:  # noqa: BLE001 - without a description the edit mode still makes something
        return ""


def warm_up() -> None:
    """Load the drawing reader and the picture engine (with one tiny picture, which is when its weights really load), so the
    child's first magic is as quick as the rest. Called when the page opens; the caller makes sure the card is free."""
    threading.Thread(target=lambda: _quiet(reader.warm), daemon=True).start()
    paint("a sunny meadow", np.full((SIZE, SIZE, 3), 255, np.uint8), seed=1, strength=0.88)


def _quiet(fn: Callable[[], None]) -> None:
    try:
        fn()
    except Exception:  # noqa: BLE001 - warming is a nicety
        pass


def engine_loaded() -> bool:
    """Is the picture server running with this toy's settings?"""
    try:
        return runtimes.sd.alive() and runtimes.sd.key == _key()
    except NotReady:
        return False


def improve(drawing: np.ndarray, look: str) -> np.ndarray:
    """A crayon drawing on blank paper, finished as a real picture in `look` (a key of LOOKS)."""
    style = LOOKS.get(look, LOOKS["cartoon"])
    seen = what_is_drawn(drawing)
    if seen:
        return paint(f"{style[0].upper() + style[1:]} showing {seen} Bright, cheerful and detailed. {KIND}", drawing, strength=0.88)
    prompt = ("This is a young child's crayon drawing. Redraw it as " + style + ". Keep the same things in the same places and "
              "colours, but make every one of them real, solid and finished, with a fitting background. No crayon lines, no paper. " + KIND)
    return paint(prompt, drawing)


def doodle(picture: np.ndarray, marks: np.ndarray, look: str) -> np.ndarray:
    """Crayon marks drawn over an existing picture become real parts of it; outside the marks the picture is kept."""
    style = LOOKS.get(look, "")
    prompt = ("A child drew colourful crayon scribbles on top of this picture to add new things to it. Turn each crayon drawing "
              "into a real part of the picture at the same place, same size and same colour, matching the picture's own style, "
              "lighting and perspective, so it looks like it was always there. Remove all crayon lines. Change nothing else. " + KIND)
    if look and not marks.any():
        prompt = "Redraw this picture as " + style + ", keeping everything in it the same and in the same places. " + KIND
    painted = paint(prompt, picture)
    return painted if not marks.any() else blend(picture, painted, _grow(marks, 0.07), 0.03)


def remove(photo: np.ndarray, scribble: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Take away the thing under the scribble and fill in what was behind it. Returns (picture, mask that was filled)."""
    hole = _grow(thing_under(photo, scribble), 0.015)
    marked = photo.copy()
    marked[hole > 0] = MARK
    prompt = ("Fill the solid magenta area with what would naturally be behind it, continuing the surrounding background, floor, "
              "walls, sky or ground seamlessly, so that nothing is there any more and no magenta is left. Do not add any new object "
              "there. Keep everything outside the magenta area exactly the same.")
    painted = paint(prompt, marked)
    return blend(photo, painted, _grow(hole, 0.01), 0.012), hole


def move(photo: np.ndarray, scribble: np.ndarray, dx: int, dy: int) -> Tuple[np.ndarray, np.ndarray]:
    """Move the thing under the scribble by (dx, dy) pixels: it is cut out, pasted at the new place, the hole it left is filled
    and its new edges are blended in. Returns (picture, the object's mask at its new place)."""
    thing = thing_under(photo, scribble)
    shift = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(thing, shift, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    moved_px = cv2.warpAffine(photo, shift, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    hole = _grow(thing, 0.015) * (1 - moved)
    pasted = photo.copy()
    pasted[hole > 0] = MARK
    edge = cv2.GaussianBlur(moved, (5, 5), 0)[:, :, None]
    pasted = (moved_px.astype(np.float32) * edge + pasted.astype(np.float32) * (1 - edge)).astype(np.uint8)
    prompt = ("Fill the solid magenta area with what would naturally be behind it, continuing the surrounding background "
              "seamlessly, so that no magenta is left and nothing new appears there. The object that was moved must stay exactly "
              "where it is now: only blend its edges, lighting and shadow into its new place. Keep everything else exactly the same.")
    painted = paint(prompt, pasted)
    ring = np.clip(_grow(moved, 0.02) - cv2.erode(moved, np.ones((9, 9), np.uint8)), 0, 1)
    return blend(pasted, painted, np.maximum(_grow(hole, 0.01), ring), 0.012), moved
