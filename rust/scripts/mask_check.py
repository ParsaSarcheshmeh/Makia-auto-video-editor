#!/usr/bin/env python3
"""Checks the Rust masks (rust/crates/server/src/masks.rs) against backend/masks.py pixel for pixel: random shapes,
sizes, rotations, feathers and inversions, odd and extreme values, and the PNG the /api/media/mask route sends (decoded).

    python3 rust/scripts/mask_check.py [--rust http://127.0.0.1:18000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "rust" / "target" / "release" / "videostudio"
sys.path.insert(0, str(ROOT / "backend"))
import masks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust", default="")
    args = ap.parse_args()
    rnd = random.Random(3)
    cases = []
    for _ in range(1000):
        spec = {"shape": rnd.choice(list(masks.SHAPES) + ["nope", None])}
        for k, lo, hi in [("x", -120, 220), ("y", -120, 220), ("w", -5, 420), ("h", -5, 420), ("rotation", -400, 400), ("feather", -5, 110), ("radius", -5, 110)]:
            if rnd.random() < 0.85:
                spec[k] = rnd.choice([rnd.uniform(lo, hi), round(rnd.uniform(lo, hi)), "12.5", None, "x"])
        spec["invert"] = rnd.choice([True, False, 0, 1, None])
        cases.append({"spec": spec, "width": rnd.choice([270, 1080, 3, 2, 1, 641, 5000]), "height": rnd.choice([480, 1920, 7, 359, 2])})
    out = subprocess.run([str(BIN), "check", "mask_alpha"], input=("\n".join(json.dumps(c) for c in cases) + "\n").encode(), capture_output=True, timeout=1200).stdout.decode().splitlines()
    bad = 0
    for c, line in zip(cases, out):
        a = masks.alpha(c["spec"], c["width"], c["height"])
        want = {"w": a.shape[1], "h": a.shape[0], "sha": hashlib.sha256(a.tobytes()).hexdigest()}
        got = json.loads(line)
        if want != got:
            bad += 1
            if bad <= 3:
                print("  DIFF", json.dumps(c), "\n     python", want, "\n     rust  ", got)
    print(f"mask pixels identical: {len(cases) - bad}/{len(cases)}")
    fits = [{"src_w": rnd.randint(1, 4000), "src_h": rnd.randint(1, 4000), "frame_w": rnd.choice([1080, 1920, 721]), "frame_h": rnd.choice([1920, 1080, 1279])} for _ in range(500)]
    out = subprocess.run([str(BIN), "check", "fitted_size"], input=("\n".join(json.dumps(c) for c in fits) + "\n").encode(), capture_output=True).stdout.decode().splitlines()
    fit_bad = sum(list(masks.fitted_size(**c)) != json.loads(line) for c, line in zip(fits, out))
    print(f"fitted sizes identical: {len(fits) - fit_bad}/{len(fits)}")
    route_bad = 0
    if args.rust:
        import httpx
        for c in cases[:60]:
            s = masks.clean(c["spec"])
            q = {k: v for k, v in s.items() if k != "invert"} | {"invert": str(s["invert"]).lower(), "width": c["width"], "height": c["height"]}
            r = httpx.get(args.rust + "/api/media/mask", params=q, trust_env=False)
            img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_UNCHANGED)
            w, h = max(8, min(1080, c["width"])), max(8, min(1920, c["height"]))
            if img is None or not np.array_equal(img[:, :, 3], masks.alpha(s, w, h)) or r.headers.get("cache-control") != "public, max-age=3600":
                route_bad += 1
        print(f"route PNGs identical when decoded: {60 - route_bad}/60")
    sys.exit(1 if bad or fit_bad or route_bad else 0)


if __name__ == "__main__":
    main()
