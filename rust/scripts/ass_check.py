#!/usr/bin/env python3
"""Checks the Rust subtitle engine (rust/crates/server/src/ass.rs) against backend/ass_engine.py, byte for byte.

Cases: every Auto Edit project in cache/auto with its own preset; every built-in preset on a real caption set; caption looks
with plate, bar, halo, custom colours, emoji and every animation; landscape, portrait and small frames; empty and odd input.
Python runs first for each case (so any word it measures is in cache/word_widths.json for both), then
`videostudio ass` prints Rust's file, and the two must be identical.

    python3 rust/scripts/ass_check.py
"""
from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "rust" / "target" / "release" / "videostudio"
sys.path.insert(0, str(ROOT / "backend"))
from ass_engine import AssEngine  # noqa: E402


def python_ass(captions, preset, w, h) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "x.ass"
        AssEngine(w, h, 30.0).generate(captions, preset, out)
        return out.read_text(encoding="utf-8")


def rust_ass(captions, preset, w, h) -> str:
    job = json.dumps({"captions": captions, "preset": preset, "width": w, "height": h}, ensure_ascii=False)
    r = subprocess.run([str(BIN), "ass", "-"], input=job.encode(), capture_output=True, cwd=ROOT, timeout=300)
    return r.stdout.decode("utf-8")


def main() -> None:
    random.seed(11)
    cases = []
    projects = sorted(ROOT.glob("cache/auto/auto_*/project.json"))
    for f in projects:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("captions"):
            cases.append((f"project {f.parent.name}", d["captions"], d.get("preset") or {}, 1080, 1920))
    sample = json.loads(projects[-1].read_text(encoding="utf-8"))["captions"][:12]
    presets = json.loads((ROOT / "presets" / "default_presets.json").read_text(encoding="utf-8"))
    for p in presets:
        cases.append((f"preset {p['id']}", sample, p, 1080, 1920))
    for w, h in [(1920, 1080), (720, 1280), (640, 360)]:
        cases.append((f"size {w}x{h}", sample, presets[0], w, h))
    looked = copy.deepcopy(sample)
    anims = sorted({p["animation_type"] for p in presets})
    for i, cap in enumerate(looked):
        cap["look"] = {"plate_enabled": i % 2 == 0, "plate_opacity": 0.45, "plate_border_width": 2 * (i % 3), "accent_enabled": i % 3 == 0,
                       "glow_strength": 6.0 * (i % 2), "glow_color": "#00FFAA", "animation_type": anims[i % len(anims)],
                       "font_family": "Lalezar", "font_weight": "Regular", "box_enabled": i % 4 != 1, "box_opacity": 0.7}
        for j, w in enumerate(cap["words"]):
            w["is_important"] = j % 3 == 0
            w["custom_color"] = "#33FF66" if j == 1 else None
            w["emoji"] = "🔥" if j == 0 else None
    cases.append(("caption looks", looked, presets[5], 1080, 1920))
    english = [{"id": "e1", "start": 0.5, "end": 2.25, "text": "Hello, world! this is (quite) a long English caption",
                "words": [{"id": f"e1_{k}", "text": t, "start": 0.5 + 0.2 * k, "end": 0.7 + 0.2 * k, "is_important": k == 2}
                          for k, t in enumerate("Hello, world! this is (quite) a long English caption".split())]}]
    for p in [x for x in presets if x["text_transform"] != "none"][:3] + [presets[-1]]:
        cases.append((f"english {p['id']}", english, p, 1080, 1920))
    cases.append(("no captions", [], presets[0], 1080, 1920))
    cases.append(("caption without words", [{"id": "x", "start": 0, "end": 1, "text": "x", "words": []}], {}, 1080, 1920))
    cases.append(("empty preset", sample[:3], {}, 1080, 1920))
    odd = copy.deepcopy(sample[:3])
    odd[0]["words"][0]["start"] = odd[0]["words"][0]["end"]  # zero-length word
    cases.append(("odd preset values", odd, {"font_size": "70", "max_words_per_line": 2.9, "box_enabled": 0, "glow_color": "#fff", "animation_type": "neon_glow",
                                              "horizontal_align": "RIGHT", "text_transform": "uppercase", "font_weight": None}, 1080, 1920))

    bad = []
    for name, caps, preset, w, h in cases:
        a = python_ass(caps, preset, w, h)
        b = rust_ass(caps, preset, w, h)
        if a != b:
            al, bl = a.splitlines(), b.splitlines()
            first = next((k for k in range(min(len(al), len(bl))) if al[k] != bl[k]), min(len(al), len(bl)))
            bad.append((name, first, al[first] if first < len(al) else "<end>", bl[first] if first < len(bl) else "<end>"))
    print(f"{len(cases) - len(bad)}/{len(cases)} subtitle files identical "
          f"({sum(len(c[1]) for c in cases)} captions; {len(projects)} real projects, {len(presets)} presets)")
    for name, line, a, b in bad[:8]:
        print(f"  DIFF {name} line {line}:\n    python {a[:220]}\n    rust   {b[:220]}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
