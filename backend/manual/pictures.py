"""A picture described in words: written as a prompt, painted several ways, checked, sharpened when chosen.

The person describes what they want in any language. The small model turns that into a detailed English
prompt for the image model (keeping the subject exactly), the image model paints a few variants, and the
small model looks at each one and answers typed yes/no questions: does it show what was asked, is it
broken, is it attractive, does it carry stray text. Variants that fail are repainted once from a prompt the
model rewrites after seeing what went wrong. Everything comes back ranked; nothing is placed on the video
until the person picks one, and only then is it sharpened to the frame size (a few seconds, so it is not
spent on variants nobody wants).

Unlike Auto Edit, nothing here forbids people or text: the description decides. Stray text is only
penalised when the description does not ask for any.
"""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ai import image as ai_image
from auto import assets, brain
from auto.decisions import Ledger

Progress = Optional[Callable[[float, str], None]]

STYLES: Dict[str, str] = {
    "auto": "",
    "photo": "natural photograph, soft daylight, shallow depth of field, sharp focus, high detail",
    "illustration": "clean illustration, crisp sharp details, soft warm colour palette, simple composition",
    "3d": "3D render, soft studio lighting, clean simple background, high detail",
    "flat": "flat vector illustration, bold simple shapes, limited colour palette",
    "watercolor": "soft watercolour painting, gentle pastel palette, visible paper texture",
    "cinematic": "cinematic photograph, dramatic lighting, shallow depth of field, rich colour",
}
_WORDS_FOR_TEXT = ("text", "title", "sign", "logo", "letters", "word", "caption", "متن", "نوشته", "لوگو", "عنوان", "تابلو")
_PERSIAN = re.compile(r"[؀-ۿ]")
PASS_SCORE = 0.6


def wants_text(description: str) -> bool:
    low = description.lower()
    return any(w in low for w in _WORDS_FOR_TEXT)


def write_prompt(description: str, context: str, language: str) -> str:
    """An English image prompt for what the person described. Their own words stay the subject; the model adds setting and light."""
    description = " ".join(description.split())
    if not _PERSIAN.search(description) and len(description.split()) >= 22:
        return description[:600]            # already a full prompt
    schema = {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}
    data, _ = brain.ask_json(
        "You write prompts for a text-to-image model. Turn the person's description (any language) into ONE English prompt of 25-50 words: keep their subject "
        "exactly as described, then add the setting, lighting and composition. No lists, no quotes. Do not add people or text unless they asked. JSON only: {\"prompt\": ...}",
        f"Description: {description}" + (f"\nThe narrator is saying (for context only): {context}" if context else ""),
        schema, temperature=0.5, max_tokens=300, language=language)
    text = " ".join(str(data.get("prompt", "")).split()) if isinstance(data, dict) else ""
    if len(text) >= 20 and not _PERSIAN.search(text):
        return text[:600]
    try:
        return ai_image.enhance_prompt(description, language)[:600]
    except Exception:
        return description[:600]


def judge(description: str, prompt: str, path: Path, ledger: Ledger, language: str) -> Dict[str, Any]:
    """Typed questions about one picture. Returns {score, answers, failed, passed, judged, objective}."""
    jpg = assets.jpeg_bytes(path)
    obj = assets.objective(path)
    state = f"The person asked for: «{description}».\nPrompt used: {prompt}\nLook at the picture."
    asked = [("matches", "Does the picture clearly show what the person asked for?", True, 0.5),
             ("broken", "Is the picture broken or distorted (warped or melted shapes, duplicated parts, strange glitches)?", False, 0.25),
             ("attractive", "Is this a clean, well-composed, attractive picture?", True, 0.15)]
    if not wants_text(description):
        asked.append(("has_text", "Does the picture contain readable text, letters, numbers or logos?", False, 0.10))
    answers: Dict[str, float] = {}
    for key, question, _want, _w in asked:
        d = brain.yes_no(f"picture.{key}", path.name, state, question, ledger=ledger, images=[jpg], language=language, note=description[:60])
        if d is not None:
            answers[key] = d.p_yes()
    if not answers:
        return {"score": 0.5, "answers": {}, "failed": [], "passed": True, "judged": False, "objective": obj}
    total = sum(w for *_x, w in asked)
    score = sum(w * (answers.get(k, 0.5) if want else 1.0 - answers.get(k, 0.5)) for k, _q, want, w in asked) / total
    failed: List[str] = []
    if answers.get("matches", 1.0) < 0.35:
        failed.append("does not show what was asked")
    if answers.get("broken", 0.0) > 0.6:
        failed.append("looks broken or distorted")
    if answers.get("has_text", 0.0) > 0.7:
        failed.append("contains stray text")
    if not obj["ok"]:
        failed.append(obj["reason"] or "unusable picture")
        score *= 0.5
    return {"score": round(score, 3), "answers": {k: round(v, 3) for k, v in answers.items()}, "failed": failed,
            "passed": not failed and score >= PASS_SCORE, "judged": True, "objective": obj}


def revise(description: str, prompt: str, path: Path, verdict: Dict[str, Any], language: str) -> Optional[str]:
    """After seeing the failed picture and what failed, the model writes a better prompt for the same subject."""
    why = "; ".join(verdict["failed"]) or "it is not clear or attractive enough"
    schema = {"type": "object", "properties": {"problems": {"type": "array", "items": {"type": "string"}}, "prompt": {"type": "string"}}, "required": ["problems", "prompt"]}
    data, _ = brain.ask_json(
        "You fix prompts for a text-to-image model. You see a picture that came out badly. List the visible `problems`, then write a new English `prompt` (25-50 words) "
        "for the SAME subject the person asked for that avoids them: one clear subject in sharp focus, a simple background, natural proportions. JSON only.",
        f"The person asked for: {description}\nOriginal prompt: {prompt}\nWhat failed: {why}", schema, images=[assets.jpeg_bytes(path)], temperature=0.5, max_tokens=400, language=language)
    text = " ".join(str(data.get("prompt", "")).split()) if isinstance(data, dict) else ""
    return text[:600] if len(text) >= 20 and not _PERSIAN.search(text) else None


def make(description: str, out_dir: Path, *, context: str = "", aspect: str = "portrait", count: int = 2, style: str = "auto", check: bool = True,
         improve: bool = True, quality: str = "standard", retries: int = 1, language: str = "fa", ledger: Optional[Ledger] = None, progress: Progress = None,
         cancel: Callable[[], None] = lambda: None) -> Dict[str, Any]:
    """`count` variants of the described picture, judged and ranked. Returns {prompt, engine, variants: [...]}.

    Each variant: {path, prompt, seed, score, answers, failed, passed, judged, attempt}. Variants are painted first
    and judged after, so the image model and the small model each load once per round.
    """
    say = lambda f, m: progress and progress(f, m)
    description = " ".join(description.split())
    if not description:
        raise ValueError("Describe the picture you want")
    count = max(1, min(4, int(count)))
    ledger = ledger or Ledger()
    out_dir.mkdir(parents=True, exist_ok=True)
    ready = bool(brain.available(language).get("ok"))
    say(0.02, "writing the prompt")
    prompt = write_prompt(description, context, language) if (improve and ready) else description
    suffix = STYLES.get(style, "")
    base_seed = int(time.time()) % 1_000_000

    def paint(text: str, n: int, attempt: int) -> Dict[str, Any]:
        result = ai_image.generate(f"{text.rstrip(' .,')}. {suffix}" if suffix else text, out_dir, aspect=aspect, quality=quality,
                                   seed=base_seed + n * 7919 + attempt * 104729, language=language)
        return {"path": result["path"], "prompt": text, "seed": result["seed"], "attempt": attempt, "model": result["model"],
                "width": result["width"], "height": result["height"]}

    variants: List[Dict[str, Any]] = []
    for n in range(count):
        cancel()
        say(0.05 + 0.4 * n / count, f"painting {n + 1} of {count}")
        variants.append(paint(prompt, n, 0))

    def check_all(items: List[Dict[str, Any]], lo: float, hi: float) -> None:
        for n, v in enumerate(items):
            cancel()
            say(lo + (hi - lo) * n / max(1, len(items)), f"checking {n + 1} of {len(items)}")
            v.update(judge(description, v["prompt"], Path(v["path"]), ledger, language) if ready and check else {"score": 0.5, "answers": {}, "failed": [], "passed": True, "judged": False})

    check_all(variants, 0.45, 0.65)
    if ready and check and retries > 0:
        for rnd in range(retries):
            bad = [(n, v) for n, v in enumerate(variants) if v["judged"] and not v["passed"]]
            if not bad:
                break
            say(0.66, "rewriting the prompts of the pictures that failed")
            better = [(n, revise(description, v["prompt"], Path(v["path"]), v, language)) for n, v in bad]
            for k, (n, text) in enumerate(better):
                if not text:
                    continue
                cancel()
                say(0.7 + 0.15 * k / len(better), f"painting picture {n + 1} again")
                again = paint(text, n, rnd + 1)
                check_all([again], 0.85, 0.95)
                if again["score"] > variants[n]["score"]:
                    variants[n] = again
    variants.sort(key=lambda v: v["score"], reverse=True)
    say(1.0, "done")
    return {"prompt": prompt, "engine": "ai" if ready else "plain", "judged": ready and check, "variants": variants}


def sharpen(path: Path, out_dir: Path, frame_width: int, flavor: str = "illustration") -> Path:
    """The chosen picture at the video's width (Real-ESRGAN x4 then a high-quality downscale; a Lanczos resize if the engine is missing)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{path.stem}_hd.png"
    try:
        return assets.upscale(path, target, "photo" if flavor in ("photo", "cinematic") else "illustration", frame_width)
    except Exception:
        shutil.copy(path, target)
        return target
