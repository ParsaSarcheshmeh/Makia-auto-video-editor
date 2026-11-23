"""AI effect creation: describe a look in words, get a recipe the editor can apply.

A *recipe* is the studio's own effect settings, nothing exotic:

    {"name", "look", "look_strength", "adjust": {...}, "effects": {id: 0..1},
     "custom_fx": [{"type", "params"}], "transition"}

The model never writes ffmpeg. It picks ids from the studio's catalogs (looks,
video effects, custom effect nodes, cut transitions) and numbers, and
`sanitize` clamps everything to the allowed range, so a confused or malicious
answer can only ever produce a valid, harmless recipe.

Without any model, `rules_recipe` maps keywords (English and Persian) to a
recipe so the feature still works offline.

Recipes can be saved as "My effects" (`ai_effects.json`) and re-applied with
one click.
"""
from __future__ import annotations

import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import custom_fx
import effects
from . import llm, router

ROOT = Path(__file__).resolve().parents[2]
SAVED_PATH = ROOT / "ai_effects.json"
_lock = threading.Lock()

ADJUST_RANGES = {
    "temperature": (-1, 1), "tint": (-1, 1), "hue": (-180, 180), "vibrance": (-1, 1), "gamma": (0.4, 2.5),
    "sharpen": (0, 1), "fade": (0, 1), "highlights": (-1, 1), "shadows": (-1, 1),
}


def sanitize(raw: Any) -> Dict[str, Any]:
    """Coerce anything into a valid recipe (unknown ids dropped, numbers clamped)."""
    r = raw if isinstance(raw, dict) else {}
    look = r.get("look") if r.get("look") in effects.LOOKS else "none"
    adjust = {}
    for key, (lo, hi) in ADJUST_RANGES.items():
        v = (r.get("adjust") or {}).get(key) if isinstance(r.get("adjust"), dict) else None
        if v is not None:
            n = effects._num(v, lo, hi)
            if abs(n - effects.DEFAULT_ADJUST[key]) > 0.01:
                adjust[key] = round(n, 3)
    fx = {}
    for key, v in (r.get("effects") or {}).items() if isinstance(r.get("effects"), dict) else []:
        if key in effects.VIDEO_EFFECTS:
            n = effects._num(v, 0, 1)
            if n > 0.05:
                fx[key] = round(n, 2)
    transition = r.get("transition") if r.get("transition") in effects.CUT_TRANSITIONS else "none"
    return {
        "name": str(r.get("name") or "My effect")[:60],
        "look": look,
        "look_strength": round(effects._num(r.get("look_strength", 1.0), 0, 1), 2),
        "adjust": adjust,
        "effects": fx,
        "custom_fx": custom_fx.clean(r.get("custom_fx")),
        "transition": transition,
    }


# ─────────────────────────────────────────────────────────────
# Offline fallback
# ─────────────────────────────────────────────────────────────
_KEYWORDS: List[tuple] = [
    (("vintage", "retro", "old", "nostalg", "قدیمی", "نوستالژی", "خاطره"), {"look": "vintage", "effects": {"grain": 0.5}, "adjust": {"fade": 0.3}, "custom_fx": [{"type": "halation", "params": {"amount": 0.35}}]}),
    (("vhs", "90s", "tape", "کاست", "نوار"), {"effects": {"vhs": 0.7, "grain": 0.3}, "custom_fx": [{"type": "scanlines", "params": {"strength": 0.5}}, {"type": "chromatic", "params": {"amount": 3}}]}),
    (("cinematic", "film", "movie", "سینمایی", "فیلم"), {"look": "cinematic", "adjust": {"fade": 0.15}, "custom_fx": [{"type": "letterbox", "params": {"ratio": 2.39}}, {"type": "halation", "params": {"amount": 0.3}}]}),
    (("dream", "soft", "glow", "رویا", "نرم", "درخشان"), {"look": "dream", "custom_fx": [{"type": "bloom", "params": {"amount": 0.55, "radius": 30}}]}),
    (("glitch", "cyber", "neon", "گلیچ", "نئون", "سایبر"), {"look": "cyber", "effects": {"glitch": 0.6}, "custom_fx": [{"type": "chromatic", "params": {"amount": 5}}, {"type": "bloom", "params": {"amount": 0.4, "radius": 18}}]}),
    (("black and white", "noir", "mono", "bw", "سیاه", "سفید"), {"look": "noir", "custom_fx": [{"type": "tone_curve", "params": {"contrast": 0.5, "lift": 0.1}}]}),
    (("warm", "golden", "sunset", "گرم", "طلایی", "غروب"), {"look": "golden", "adjust": {"temperature": 0.3}}),
    (("cold", "cool", "winter", "ice", "سرد", "زمستان"), {"look": "cool", "adjust": {"temperature": -0.3}}),
    (("vivid", "colorful", "pop", "bright", "رنگی", "شاداب", "روشن"), {"look": "vivid", "custom_fx": [{"type": "clarity", "params": {"amount": 0.5}}]}),
    (("moody", "dark", "dramatic", "تیره", "دراماتیک"), {"look": "moody", "custom_fx": [{"type": "tone_curve", "params": {"contrast": 0.6, "lift": 0.15}}]}),
    (("fisheye", "wide", "bulge", "فیش"), {"custom_fx": [{"type": "lens", "params": {"strength": 0.5}}]}),
    (("pop of color", "color pop", "red only", "رنگ قرمز"), {"custom_fx": [{"type": "color_pop", "params": {}}]}),
]


def rules_recipe(prompt: str) -> Dict[str, Any]:
    """Keyword recipe for when no model is available."""
    text = prompt.lower()
    merged: Dict[str, Any] = {"adjust": {}, "effects": {}, "custom_fx": []}
    for words, part in _KEYWORDS:
        if any(w in text for w in words):
            merged["look"] = merged.get("look") or part.get("look")
            merged["adjust"].update(part.get("adjust", {}))
            merged["effects"].update(part.get("effects", {}))
            merged["custom_fx"] += part.get("custom_fx", [])
    merged["name"] = prompt[:40].strip() or "My effect"
    return sanitize(merged)


# ─────────────────────────────────────────────────────────────
# Model-made recipe
# ─────────────────────────────────────────────────────────────
def _schema() -> Dict[str, Any]:
    number_params = {p["id"]: {"type": "number"} for n in custom_fx.catalog() for p in n["params"] if p["type"] == "number"}
    color_params = {p["id"]: {"type": "string"} for n in custom_fx.catalog() for p in n["params"] if p["type"] == "color"}
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "look": {"type": "string", "enum": list(effects.LOOKS)},
            "look_strength": {"type": "number"},
            "adjust": {"type": "object", "properties": {k: {"type": "number"} for k in ADJUST_RANGES}},
            "effects": {"type": "object", "properties": {k: {"type": "number"} for k in effects.VIDEO_EFFECTS}},
            "custom_fx": {"type": "array", "items": {"type": "object", "properties": {
                "type": {"type": "string", "enum": list(custom_fx.NODES)},
                "params": {"type": "object", "properties": {**number_params, **color_params}}},
                "required": ["type"]}},
            "transition": {"type": "string", "enum": list(effects.CUT_TRANSITIONS)},
        },
        "required": ["name", "look", "look_strength", "custom_fx"],
    }


def _system() -> str:
    def describe(node: Dict[str, Any]) -> str:
        parts = []
        for p in node["params"]:
            parts.append(f"{p['id']} {p['min']}..{p['max']}" if p["type"] == "number" else f"{p['id']} #hex")
        return f"{node['id']} ({', '.join(parts)})"

    nodes = "; ".join(describe(n) for n in custom_fx.catalog())
    adj = ", ".join(f"{k} {lo}..{hi}" for k, (lo, hi) in ADJUST_RANGES.items())
    return (
        "You are a colourist and video effects designer. Turn the user's description into a recipe using ONLY these tools.\n"
        f"look (base colour grade): {', '.join(effects.LOOKS)}. look_strength 0..1.\n"
        f"adjust (fine colour, all optional): {adj}.\n"
        f"effects (each 0..1): {', '.join(effects.VIDEO_EFFECTS)}.\n"
        f"custom_fx nodes (up to 5, applied in order, params optional): {nodes}.\n"
        f"transition between cuts: {', '.join(effects.CUT_TRANSITIONS)}.\n"
        "Use few, well-chosen tools rather than everything; keep subtle values subtle. `name` is a short title in the "
        "user's language. Reply as JSON only."
    )


def create(prompt: str, language: str = "en") -> Dict[str, Any]:
    """Recipe for a text description: model first, keyword rules as fallback."""
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Describe the look you want")
    try:
        router.resolve("effects", language)
        data, meta = llm.complete_json("effects", _system(), prompt, language=language, schema=_schema(),
                                       temperature=0.5, max_tokens=900)
        recipe = sanitize(data)
        if recipe["look"] == "none" and not recipe["custom_fx"] and not recipe["effects"] and not recipe["adjust"]:
            raise ValueError("empty recipe")
        return {"recipe": recipe, "engine": "ai", "model": meta.get("label"), "error": None}
    except Exception as exc:  # no model, model down or unusable answer: keywords still produce something
        return {"recipe": rules_recipe(prompt), "engine": "rules", "model": None, "error": str(exc)}


# ─────────────────────────────────────────────────────────────
# "My effects": saved recipes
# ─────────────────────────────────────────────────────────────
def _read() -> List[Dict[str, Any]]:
    try:
        data = json.loads(SAVED_PATH.read_text(encoding="utf-8"))
        return [d for d in data if isinstance(d, dict) and d.get("id")] if isinstance(data, list) else []
    except Exception:
        return []


def _write(items: List[Dict[str, Any]]) -> None:
    tmp = SAVED_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, SAVED_PATH)


def list_saved() -> List[Dict[str, Any]]:
    with _lock:
        return _read()


def save(recipe: Dict[str, Any], name: str = "", saved_id: str = "") -> Dict[str, Any]:
    clean = sanitize(recipe)
    if name.strip():
        clean["name"] = name.strip()[:60]
    with _lock:
        items = _read()
        entry = {"id": saved_id or "fx_" + secrets.token_hex(4), "created": int(time.time()), **clean}
        items = [i for i in items if i["id"] != entry["id"]][:199]
        items.insert(0, entry)
        _write(items)
        return entry


def delete_saved(saved_id: str) -> None:
    with _lock:
        _write([i for i in _read() if i["id"] != saved_id])


# ─────────────────────────────────────────────────────────────
# Preview
# ─────────────────────────────────────────────────────────────
def preview_frame(video: Path, at: float, recipe: Dict[str, Any], out: Path, width: int = 540) -> Path:
    """Render one frame with the recipe applied, as the export would draw it.

    Uses the same filter builders as the real export, so what you see is what
    you get. (Effects that move over time, like shake or zoom, show their first
    instant here.)
    """
    import subprocess
    from editor import probe_media

    r = sanitize(recipe)
    info = probe_media(video)
    w = max(64, min(width, info["width"] or width)) // 2 * 2
    h = max(2, round(w * (info["height"] or w) / (info["width"] or w)) // 2 * 2)
    chain = effects.look_filters(r["look"], r["look_strength"]) + effects.adjust_filters(r["adjust"]) \
        + effects.video_effect_filters(r["effects"], w, h, 1.0)
    graph = f"[0:v]scale={w}:{h}" + ("," + ",".join(chain) if chain else "") + "[b0]"
    segs, last = custom_fx.segments(r["custom_fx"], "b0")
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, at):.3f}", "-i", str(video), "-filter_complex", ";".join([graph] + segs),
         "-map", f"[{last}]", "-frames:v", "1", "-q:v", "3", str(out)],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError("Could not render the preview: " + (proc.stderr.strip().splitlines() or ["ffmpeg failed"])[-1])
    return out
