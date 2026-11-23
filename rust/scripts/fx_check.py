#!/usr/bin/env python3
"""Checks the Rust filter builders (rust/crates/server/src/effects.rs) against backend/effects.py on thousands of inputs:
every look x strengths, random adjustments, every video effect x amounts x frame sizes, zoom lists (random, malformed, and
the real ones in cache/auto projects), cut transitions and audio chains. Also the /api/effects/catalog answer.

    python3 rust/scripts/fx_check.py [--rust http://127.0.0.1:18000]
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "rust" / "target" / "release" / "videostudio"
sys.path.insert(0, str(ROOT / "backend"))
import effects as fx  # noqa: E402


def rust(name: str, cases):
    lines = "\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n"
    out = subprocess.run([str(BIN), "check", name], input=lines.encode(), capture_output=True, cwd=ROOT, timeout=600).stdout.decode()
    return [json.loads(x) for x in out.splitlines()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust", default="")
    args = ap.parse_args()
    rnd = random.Random(5)
    amount = lambda: rnd.choice([0, 0.005, 0.01, 0.0125, 0.02, 0.1, 0.25, 0.333, 0.5, 0.625, 0.75, 0.875, 0.99, 1, 1.5, -1, "0.4", None, "x", "nan", "inf"])
    suites = {}

    suites["look_filters"] = ([{"look_id": k, "strength": s} for k in list(fx.LOOKS) + [None, "", "nope", 5]
                               for s in [0, 0.005, 0.0105, 0.3, 0.5, 0.6666, 0.98, 0.99, 0.995, 1, 1.4]],
                              lambda c: fx.look_filters(c["look_id"], c["strength"]))

    keys = list(fx.DEFAULT_ADJUST)
    def adjust_value():
        v = amount()
        return v * rnd.choice([1, 2, 180]) if isinstance(v, (int, float)) and v == v else v
    adj = [{"adjust": {k: adjust_value() for k in rnd.sample(keys, rnd.randint(0, len(keys)))}} for _ in range(400)]
    adj += [{"adjust": None}, {"adjust": {"gamma": 1.005}}, {"adjust": {"hue": 0.5}}, {"adjust": {"temperature": -0.01}}]
    suites["adjust_filters"] = (adj, lambda c: fx.adjust_filters(c["adjust"]))

    effs = []
    for _ in range(600):
        effs.append({"effects": {k: amount() for k in rnd.sample(list(fx.VIDEO_EFFECTS) + ["unknown"], rnd.randint(0, 4))},
                     "width": rnd.choice([1080, 1920, 720, 641, 3, 1]), "height": rnd.choice([1920, 1080, 1280, 359]),
                     "duration": rnd.choice([0.0, 0.05, 1.5, 12.345, 94.79327])})
    suites["video_effect_filters"] = (effs, lambda c: fx.video_effect_filters(c["effects"], c["width"], c["height"], c["duration"]))

    zooms = []
    for f in sorted(ROOT.glob("cache/auto/auto_*/project.json")):
        e = json.loads(f.read_text(encoding="utf-8")).get("edit") or {}
        zooms.append({"zooms": e.get("zooms") or [], "trim_start": float(e.get("trimStart") or 0), "width": 1080, "height": 1920})
    for _ in range(300):
        zs = []
        for _ in range(rnd.randint(0, 6)):
            a = rnd.uniform(0, 60)
            z = {"start": a, "end": a + rnd.choice([0.05, 0.1, 0.2, 1.3, 4.0])}
            for k in ["amount", "ramp_in", "ramp_out", "ramp", "fx", "fy", "kind"]:
                if rnd.random() < 0.4:
                    z[k] = rnd.choice(["shot", "emphasis"]) if k == "kind" else rnd.choice([0, 0.01, 0.03, 0.25, 0.5, 2.9, 5, None, "0.2"])
            if rnd.random() < 0.05:
                z["start"] = None
            zs.append(z if rnd.random() > 0.03 else "bad")
        zooms.append({"zooms": zs, "trim_start": rnd.choice([0, 1.25, 7.5]), "width": rnd.choice([1080, 1]), "height": 1920})
    suites["zoom_moment_filters"] = (zooms, lambda c: fx.zoom_moment_filters(c["zooms"], c["trim_start"], c["width"], c["height"]))

    cuts = [{"kind": k, "junctions": [rnd.uniform(0, 90) for _ in range(rnd.randint(0, 70))] + [0.01, 0.05], "width": 1080, "height": 1920}
            for k in list(fx.CUT_TRANSITIONS) + ["dissolve", "nope"] for _ in range(6)]
    suites["cut_transition_filters"] = (cuts, lambda c: fx.cut_transition_filters(c["kind"], c["junctions"], c["width"], c["height"]))

    audio = []
    for p in list(fx.AUDIO_PRESETS) + [None, "nope"]:
        for _ in range(6):
            a = {"preset": p}
            for k in ["denoise", "bass", "mid", "treble", "pitch", "normalize"]:
                if rnd.random() < 0.5:
                    a[k] = rnd.choice([True, False, 0, 0.05, 0.1, 0.2, -3.5, 7, 12, 13, -24, "2", None])
            audio.append({"fx": a, "sample_rate": rnd.choice([48000, 44100])})
    audio.append({"fx": None, "sample_rate": 48000})
    suites["audio_fx_chain"] = (audio, lambda c: fx.audio_fx_chain(c["fx"], c["sample_rate"]))
    suites["audio_tempo_factor"] = ([{"preset": p} for p in list(fx.AUDIO_PRESETS) + [None]], lambda c: fx.audio_tempo_factor(c["preset"]))

    total = bad = 0
    for name, (cases, py) in suites.items():
        expect = [py(c) for c in cases]
        got = rust(name, cases)
        diffs = [(c, e, g) for c, e, g in zip(cases, expect, got) if e != g]
        total += len(cases)
        bad += len(diffs) + abs(len(got) - len(cases))
        print(f"  {name:24s} {len(cases) - len(diffs)}/{len(cases)} identical")
        for c, e, g in diffs[:3]:
            print(f"     input  {json.dumps(c, ensure_ascii=False)[:300]}\n     python {e}\n     rust   {g}")
    if args.rust:
        import httpx
        same = httpx.get(args.rust + "/api/effects/catalog", trust_env=False).json() == fx.catalog()
        print(f"  catalog route identical: {same}")
        bad += 0 if same else 1
    print(f"\n{total - bad}/{total} filter strings identical")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
