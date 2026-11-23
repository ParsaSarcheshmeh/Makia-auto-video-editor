"""Make the pictures, look at each one, and remake the ones that are not good.

For every picture slot the planner chose:

    draw      the image model paints it from the slot's prompt (one process per image)
    check     numbers first (blank? blurry?), then the small model *looks* at it and
              answers six typed questions, each with a probability:
                matches      does it show the subject?              want yes
                concrete     a real recognisable thing, not a glow?  want yes
                fits         does it suit what the narrator says?   want yes
                has_text     readable letters / numbers / logos?    want NO
                has_people   a person, a face, hands?               want NO
                broken       warped, melted or duplicated shapes?   want NO
                attractive   clean, well composed?                  want yes
    decide    the answers are combined into one score; a hard failure (text,
              brokenness, people, not the subject) always means "remake"
    remake    the model is shown the failed picture and the failed checks and writes a
              better prompt; a new seed is used. Up to `image_retries` times.
    keep      the best-scoring attempt is kept, even if none passed, and an unsure or
              failed picture is flagged for the Review tab instead of being hidden.

The GPU holds one heavy model at a time, so the work is done in *rounds*: paint every
pending picture, then judge every picture, then write prompts for the failures, then paint
again. That is three engine swaps per round for the whole video instead of two per picture.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ai import image as ai_image, improve

from . import brain, lettering, planner
from .decisions import Ledger
from .options import Options

Progress = Optional[Callable[[float, str], None]]

PASS_SCORE = 0.65
HARD = {"has_text": 0.6, "broken": 0.6, "has_people": 0.7}   # a "yes" above this is a failure whatever the score
MIN_MATCH = 0.35


# ─────────────────────────────────────────────────────────────
# Seeing a picture
# ─────────────────────────────────────────────────────────────
def jpeg_bytes(path: Path, max_side: int = 640) -> bytes:
    """A small JPEG of the picture for the model (small models read ~600 px as well as more)."""
    scale = f"scale='if(gt(iw,ih),{max_side},-2)':'if(gt(iw,ih),-2,{max_side})'"
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", scale, "-frames:v", "1", "-q:v", "4", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                          capture_output=True, timeout=60)
    return proc.stdout


def objective(path: Path) -> Dict[str, Any]:
    """Cheap checks no model is needed for: is the picture blank, and is it sharp enough?"""
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=256:-2,format=gray", "-frames:v", "1", "-f", "rawvideo", "-"],
                          capture_output=True, timeout=60)
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    if raw.size < 256 * 64:
        return {"ok": False, "reason": "unreadable"}
    img = raw[: (raw.size // 256) * 256].reshape(-1, 256).astype(np.float32)
    lap = img[1:-1, 1:-1] * 4 - img[:-2, 1:-1] - img[2:, 1:-1] - img[1:-1, :-2] - img[1:-1, 2:]
    sharp, spread = float(lap.var()), float(np.percentile(img, 95) - np.percentile(img, 5))
    blank = float(img.std()) < 8.0
    return {"ok": not blank and sharp > 15.0, "sharpness": round(sharp, 1), "contrast": round(spread, 1), "blank": blank,
            "reason": "blank picture" if blank else ("too blurry" if sharp <= 15.0 else "")}


# ─────────────────────────────────────────────────────────────
# Judging
# ─────────────────────────────────────────────────────────────
QUESTIONS: List[Tuple[str, str, bool]] = [
    # key, question, wanted answer is yes?
    ("matches", "Does the picture clearly show the described subject?", True),
    ("concrete", "Is the main subject a real, recognisable thing (an object, food, plant, animal, place or body part), not an abstract glow, blob or pattern?", True),
    ("fits", "Does this picture suit what the narrator is saying at this moment?", True),
    ("has_text", "Does the picture contain any readable text, letters, numbers, signs or logos?", False),
    ("has_people", "Does the picture show a person, a face or hands?", False),
    ("broken", "Is the picture broken or distorted (warped or melted shapes, duplicated parts, strange glitches)?", False),
    ("attractive", "Is this a clean, well-composed, attractive picture suitable for an educational video?", True),
]
WEIGHTS = {"matches": 0.30, "concrete": 0.10, "fits": 0.15, "has_text": 0.12, "has_people": 0.08, "broken": 0.15, "attractive": 0.10}


ACTION_QUESTIONS = {"has_people": "Does the picture show a detailed, realistic or distorted human face?"}   # an action picture may show hands or a faceless figure


def judge(slot: Dict[str, Any], path: Path, ledger: Ledger, language: str) -> Dict[str, Any]:
    """Ask the six questions about one picture. Returns {score, answers, failed, passed, unsure}."""
    jpg = jpeg_bytes(path)
    obj = objective(path)
    if slot.get("judge_as"):
        # A picture whose writing is added afterwards (lettering.py) is judged as what the image model was asked for, an empty
        # surface. Told the narrator's sentence ("three days"), the judge fails an empty calendar page for not showing it.
        state = f"Subject to be shown: {slot['judge_as']}.\nImage prompt that was used: {slot['prompt']}\nLook at the picture."
    else:
        state = (f"Subject to be shown: {slot['concept']}.\nImage prompt that was used: {slot['prompt']}\n"
                 f"The narrator (Persian) says: «{slot.get('sentence_text', '')}»"
                 + (f" (in English: {slot['sentence_english']})" if slot.get("sentence_english") else "") + "\nLook at the picture.")
    answers: Dict[str, float] = {}
    for key, question, _ in QUESTIONS:
        if slot.get("kind") == "action":
            question = ACTION_QUESTIONS.get(key, question)
        d = brain.yes_no(f"image.{key}", slot["id"], state, question, ledger=ledger, images=[jpg], language=language, note=slot["concept"])
        if d is not None:
            answers[key] = d.p_yes()
    if not answers:
        return {"score": 0.0, "answers": {}, "failed": ["the judge model was unavailable"], "passed": False, "unsure": True, "objective": obj, "judged": False}
    score = 0.0
    for key, _, want_yes in QUESTIONS:
        p = answers.get(key, 0.5)
        score += WEIGHTS[key] * (p if want_yes else 1.0 - p)
    failed: List[str] = []
    if answers.get("matches", 1.0) < MIN_MATCH:
        failed.append("does not show the subject")
    if answers.get("concrete", 1.0) < 0.3:
        failed.append("is abstract, not a recognisable subject")
    for key, limit in HARD.items():
        if answers.get(key, 0.0) > limit:
            failed.append({"has_text": "contains text or letters", "broken": "looks broken or distorted", "has_people": "shows people"}[key])
    if not obj["ok"]:
        failed.append(obj["reason"] or "unusable picture")
        score *= 0.5
    passed = not failed and score >= PASS_SCORE
    return {"score": round(score, 3), "answers": {k: round(v, 3) for k, v in answers.items()}, "failed": failed, "passed": passed,
            "unsure": not passed and not failed, "objective": obj, "judged": True}


_REVISE_SCHEMA = {"type": "object", "properties": {"problems": {"type": "array", "items": {"type": "string"}}, "prompt": {"type": "string"}},
                  "required": ["problems", "prompt"]}


def revise_prompt(slot: Dict[str, Any], path: Path, verdict: Dict[str, Any], language: str) -> Optional[str]:
    """Show the model the failed picture and what failed; it writes a better English prompt."""
    why = "; ".join(verdict["failed"]) or "it is not clear or attractive enough"
    data, _ = brain.ask_json(
        "You fix prompts for a text-to-image model. You are shown a picture that came out badly and the original prompt. "
        "List the visible `problems`, then write a new English `prompt` (25-45 words) that avoids them: ONE real, concrete, recognisable object in sharp "
        "focus on a simple background (if the picture was blurry, abstract or glowing, choose a different concrete everyday object that stands for the idea; "
        "never words like glowing, ethereal, abstract, soft focus, silhouette), no text, no letters, no faces"
        + (" (an action picture may show hands or a faceless stylised figure doing it)" if slot.get("kind") == "action" else ", no people")
        + ". Output JSON only.",
        f"Subject: {slot['concept']}\nOriginal prompt: {slot['prompt']}\nWhat failed: {why}",
        _REVISE_SCHEMA, images=[jpeg_bytes(path)], temperature=0.5, max_tokens=400, language=language)
    if not isinstance(data, dict):
        return None
    text = " ".join(str(data.get("prompt", "")).split())
    return text[:400] if len(text) >= 20 and not any("؀" <= ch <= "ۿ" for ch in text) else None


# ─────────────────────────────────────────────────────────────
# Painting
# ─────────────────────────────────────────────────────────────
def aspect_for(width: int, height: int) -> str:
    if height > width * 1.2:
        return "portrait"
    if width > height * 1.2:
        return "landscape"
    return "square"


def paint(slot: Dict[str, Any], out_dir: Path, options: Options, aspect: str, attempt: int, base_seed: int) -> Path:
    """One picture from the slot's current prompt. Returns the file path."""
    result = ai_image.generate(planner.final_prompt(slot, options), out_dir, aspect=aspect, quality=options.image_quality,
                               seed=base_seed + attempt * 7919, language=options.language)
    target = out_dir / f"{slot['id']}_try{attempt}.png"
    shutil.move(result["path"], target)
    return target


def upscale(path: Path, target: Path, flavor: str, frame_width: int) -> Path:
    """Real-ESRGAN x4 then a high-quality downscale to the frame width (a supersampled, crisp result).

    Falls back to a plain Lanczos resize if the engine is missing or fails: a soft picture is
    better than no picture.
    """
    binary = improve.REALESRGAN
    model = "realesrgan-x4plus" if flavor == "photo" else "realesrgan-x4plus-anime"
    big = target.with_name(target.stem + "_x4.png")
    ok = False
    if binary.is_file():
        proc = subprocess.run([str(binary), "-i", str(path), "-o", str(big), "-n", model, "-s", "4", "-m", str(improve.REALESRGAN_MODELS), "-f", "png"],
                              capture_output=True, text=True, timeout=600)
        ok = proc.returncode == 0 and big.is_file()
    src = big if ok else path
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", f"scale={frame_width}:-2:flags=lanczos", str(target)], check=True, capture_output=True, timeout=120)
    big.unlink(missing_ok=True)
    return target


def upscale_many(pairs: List[Tuple[Path, Path]], flavor: str, frame_width: int) -> List[Path]:
    """`upscale()` for a whole set of pictures with ONE start of Real-ESRGAN: `pairs` is (painted picture, where its sharp copy
    goes). Returns the targets that were written; the caller does the missing ones one at a time.

    The engine takes a folder as readily as a file, and loading its model is most of what one small picture costs (2.4 s for one
    picture, 3.8 s for four), so the pictures are linked into a folder, sharpened together, then each is sized to the frame.
    The result is byte for byte what `upscale()` writes."""
    binary = improve.REALESRGAN
    if len(pairs) < 2 or not binary.is_file():
        return []
    model = "realesrgan-x4plus" if flavor == "photo" else "realesrgan-x4plus-anime"
    done: List[Path] = []
    with tempfile.TemporaryDirectory(dir=pairs[0][1].parent) as tmp:
        src_dir, big_dir = Path(tmp) / "in", Path(tmp) / "x4"
        src_dir.mkdir()
        big_dir.mkdir()
        for k, (src, _) in enumerate(pairs):
            shutil.copy(src, src_dir / f"{k:03d}.png")
        proc = subprocess.run([str(binary), "-i", str(src_dir), "-o", str(big_dir), "-n", model, "-s", "4", "-m", str(improve.REALESRGAN_MODELS), "-f", "png"],
                              capture_output=True, text=True, timeout=600 + 60 * len(pairs))
        if proc.returncode != 0:
            return []
        for k, (_, target) in enumerate(pairs):
            big = big_dir / f"{k:03d}.png"
            if not big.is_file():
                continue
            fit = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(big), "-vf", f"scale={frame_width}:-2:flags=lanczos", str(target)], capture_output=True, timeout=120)
            if fit.returncode == 0 and target.is_file():
                done.append(target)
    return done


# ─────────────────────────────────────────────────────────────
# The loop
# ─────────────────────────────────────────────────────────────
def stamp_no(path: Path, target: Optional[Path] = None) -> Path:
    """The picture with a red "do not" mark drawn over it (a ring and a bar from the top left to the bottom right), saved beside it
    as `<name>_no.png`. Drawn by code, not by the image model: a model asked for "no salt" paints more salt, or letters.

    The mark is as wide as 78% of the picture's shorter side, with a thin white rim so it reads on any colour."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read {path}")
    h, w = img.shape[:2]
    r = int(0.39 * min(w, h))
    cx, cy = w // 2, h // 2
    thick = max(6, int(r * 0.2))
    off = int((r - thick / 2) * 0.7071)
    for colour, extra in (((255, 255, 255), max(2, int(thick * 0.22))), ((46, 29, 225), 0)):      # blue, green, red: white first, then red on top
        cv2.circle(img, (cx, cy), r, colour, thick + 2 * extra, cv2.LINE_AA)
        cv2.line(img, (cx - off, cy - off), (cx + off, cy + off), colour, thick + 2 * extra, cv2.LINE_AA)
    target = target or path.with_name(path.stem + "_no.png")
    if not cv2.imwrite(str(target), img):
        raise ValueError(f"Cannot write {target}")
    return target


def make_images(slots: List[Dict[str, Any]], out_dir: Path, options: Options, ledger: Ledger, *, frame_w: int, frame_h: int,
                progress: Progress = None, cancel: Callable[[], None] = lambda: None) -> List[Dict[str, Any]]:
    """Paint, judge and remake until every slot has its best picture. Returns one result dict per slot.

    Each result: {id, path, score, passed, flagged, attempts: [{try, prompt, score, answers, failed, path}]}.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    say = lambda f, m: progress and progress(f, m)
    aspect = aspect_for(frame_w, frame_h)
    base_seed = int(time.time()) % 1_000_000
    state: Dict[str, Dict[str, Any]] = {s["id"]: {"slot": dict(s), "attempts": [], "best": None, "done": False} for s in slots}
    # Pictures that only make sense with words or numbers in them (a calendar, a price, a sign): the image model is asked for the
    # scene with the place for the writing left blank, and the writing is set on it afterwards by code (lettering.py).
    if getattr(options, "lettering", True):
        for st in state.values():
            cancel()
            try:
                st["lettering"] = lettering.plan(st["slot"], options.language, ledger)
            except Exception:
                st["lettering"] = None
            if st["lettering"]:
                st["slot"]["prompt"] = lettering.scene_prompt(st["lettering"])
                st["slot"]["judge_as"] = f"a blank {st['lettering']['surface']} with nothing written on it"
    rounds = 1 + options.image_retries
    total_work = len(slots) * rounds

    for rnd in range(rounds):
        pending = [st for st in state.values() if not st["done"]]
        if not pending:
            break
        # 1. paint everything pending (one engine: the image model)
        for n, st in enumerate(pending):
            cancel()
            slot = st["slot"]
            say((rnd * len(slots) + n) / total_work * 0.7, f"painting {slot['id']} (try {rnd + 1} of {rounds})")
            try:
                st["path"] = paint(slot, out_dir, options, aspect, rnd, base_seed)
            except Exception as exc:        # an engine failure for one picture must not end the job
                st["path"] = None
                st["attempts"].append({"try": rnd, "prompt": slot["prompt"], "error": str(exc)[:300], "score": 0.0})
        # 2. judge everything just painted (one engine: the small model)
        # Each picture is judged on its own, so several are in the model at once; their verdicts are then taken in order.
        painted = [st for st in pending if st.get("path") is not None]
        cancel()
        say((rnd * len(slots)) / total_work * 0.7 + 0.35 / max(1, rounds), f"checking {len(painted)} picture{'s' if len(painted) != 1 else ''}")
        verdicts = brain.together(lambda st: judge(st["slot"], st["path"], ledger, options.language), painted)
        for st, verdict in zip(painted, verdicts):
            slot = st["slot"]
            attempt = {"try": rnd, "prompt": slot["prompt"], "path": str(st["path"]), **{k: verdict[k] for k in ("score", "answers", "failed", "passed", "objective")}}
            st["attempts"].append(attempt)
            if st["best"] is None or verdict["score"] > st["best"]["score"]:
                st["best"] = {**attempt, "unsure": verdict["unsure"]}
            st["verdict"] = verdict
            if verdict["passed"] or not verdict["judged"]:
                st["done"] = True
        # 3. write better prompts for the failures (same engine as 2: no swap)
        if rnd < rounds - 1:
            for st in [x for x in pending if not x["done"] and x.get("path")]:
                cancel()
                better = revise_prompt(st["slot"], st["path"], st["verdict"], options.language)
                if better:
                    st["slot"]["prompt"] = lettering.scene_prompt({**st["lettering"], "scene": better}) if st.get("lettering") else better

    results: List[Dict[str, Any]] = []
    say(0.8, "sharpening the pictures")
    try:
        sharp = set() if getattr(options, "draft", False) else set(upscale_many([(Path(state[s["id"]]["best"]["path"]), out_dir / f"{s['id']}.png") for s in slots if state[s["id"]]["best"]], options.image_flavor, frame_w))
    except Exception:
        sharp = set()
    for k, slot in enumerate(slots):
        st = state[slot["id"]]
        best = st["best"]
        if best is None:
            results.append({"id": slot["id"], "path": "", "score": 0.0, "passed": False, "flagged": True, "attempts": st["attempts"], "prompt": st["slot"]["prompt"]})
            continue
        final = out_dir / f"{slot['id']}.png"
        try:
            if getattr(options, "draft", False):        # a draft's pictures are only sized to the frame (and so not kept for the real run)
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", best["path"], "-vf", f"scale={frame_w}:-2:flags=lanczos", str(final)], check=True, capture_output=True, timeout=120)
            elif final not in sharp:
                upscale(Path(best["path"]), final, options.image_flavor, frame_w)
        except Exception:
            shutil.copy(best["path"], final)
        written: Optional[Dict[str, Any]] = None
        if st.get("lettering"):
            try:
                written = lettering.letter(st["lettering"], final)
            except Exception as exc:      # a picture without its writing is still shown; the note says why
                written = {"error": str(exc)[:200], "items": st["lettering"]["items"]}
        crossed = ""
        if slot.get("sense") == "negated":            # the narrator says NOT to: the same picture with the mark, for the moment the "not" is said
            try:
                crossed = str(stamp_no(final))
            except Exception:
                crossed = ""
        results.append({"id": slot["id"], "path": str(final), "score": best["score"], "passed": best["passed"], "flagged": not best["passed"],
                        "answers": best["answers"], "failed": best["failed"], "attempts": st["attempts"], "prompt": st["slot"]["prompt"], "crossed": crossed, "lettering": written})
        say(0.8 + 0.2 * (k + 1) / len(slots), "sharpening the pictures")
    return results
