#!/usr/bin/env python3
"""Checks the Rust enhancement, sound clean-up and compression commands (enhancer.rs, audio_restorer.rs,
compressor.rs) against backend/enhancer.py, audio_restorer.py and compressor.py.

Thousands of generated configs, honest ones and hostile ones (wrong types, NaN, infinity, text with filter syntax in
it, missing parts, parts that are not objects), must give the same filter chains, the same ffmpeg command, or the
same error text.

    /home/parsa/video-subtitle-ai/venv/bin/python3 rust/scripts/enhance_check.py
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "rust" / "target" / "release" / "videostudio"
sys.path.insert(0, str(ROOT / "backend"))
import audio_restorer  # noqa: E402
import compressor  # noqa: E402
import enhancer  # noqa: E402

rnd = random.Random(13)
VIDEOS = [str(ROOT / "uploads" / "ui_src_h264.mp4")] + [str(p) for p in sorted((ROOT / "uploads").glob("*.mp4"))[:3]]
WEIRD = [None, True, False, "", "abc", "1.5", " 2 ", "nan", "inf", "-inf", [], {}, [1], {"a": 1}, "weak;rm -rf", "lanczos:x=1", "1e400"]


def num(lo: float, hi: float):
    r = rnd.random()
    if r < 0.15:
        return rnd.choice(WEIRD)
    if r < 0.3:
        return rnd.randint(int(lo) - 5, int(hi) + 5)
    if r < 0.4:
        return str(round(rnd.uniform(lo, hi), 3))
    return round(rnd.uniform(lo - 1, hi + 1), rnd.choice([0, 2, 4, 7]))


def word(choices):
    r = rnd.random()
    if r < 0.2:
        return rnd.choice(WEIRD)
    if r < 0.3:
        return " " + rnd.choice(choices).upper() + " "
    return rnd.choice(choices + [" " + choices[0] + " "])


def part(fields: dict):
    r = rnd.random()
    if r < 0.05:
        return rnd.choice([None, "x", 3, []])
    out = {"enabled": rnd.choice([True, False, 1, 0, "yes", "", None])}
    for k, gen in fields.items():
        if rnd.random() < 0.8:
            out[k] = gen()
    return out


def audio_part():
    return part({
        "denoise": lambda: rnd.choice([True, False, 1, "", None]),
        "denoise_engine": lambda: word(["ai", "classic", "AI", "fft"]),
        "denoise_strength": lambda: num(0, 1),
        "noise_floor": lambda: num(-90, -10),
        "declick": lambda: rnd.choice([True, False, None, 0]),
        "declip": lambda: rnd.choice([True, False, None, 0]),
        "highpass_hz": lambda: num(0, 400),
        "presence_db": lambda: num(-2, 10),
        "treble_boost_db": lambda: num(-2, 10),
        "dialogue_enhance": lambda: num(-1, 4),
        "compressor": lambda: rnd.choice([True, False, None, "1"]),
        "loudnorm": lambda: rnd.choice([True, False, None, 1]),
        "target_lufs": lambda: num(-30, -5),
    })


def enhance_cfg() -> dict:
    cfg = {}
    parts = {
        "deblock": lambda: part({"filter": lambda: word(["weak", "strong"]), "block": lambda: num(0, 80)}),
        "denoise": lambda: part({"temporal": lambda: num(0, 1.2), "spatial": lambda: num(0, 35)}),
        "upscale": lambda: part({"target_width": lambda: num(0, 8000), "target_height": lambda: num(0, 8000),
                                 "filter": lambda: word(["lanczos", "bicubic", "spline36", "point"]), "dither": lambda: word(["none", "error_diffusion", "ordered"])}),
        "sharpen": lambda: part({"strength": lambda: num(0, 1.2), "type": lambda: word(["cas", "unsharp"])}),
        "color_grade": lambda: part({"contrast": lambda: num(0, 3.5), "saturation": lambda: num(0, 3.5), "brightness": lambda: num(-1.5, 1.5),
                                     "deband": lambda: rnd.choice([True, False, None, 0])}),
        "audio": audio_part,
    }
    for k, gen in parts.items():
        if rnd.random() < 0.7:
            cfg[k] = gen()
    if rnd.random() < 0.3:
        cfg["video_codec"] = word(["h264_nvenc", "libx264", "hevc_nvenc"])
    return cfg


def compress_cfg() -> dict:
    cfg = {}
    pick = {
        "codec": lambda: word(["h264", "hevc", "av1", "hevc_nvenc", "libsvtav1", "libx265", "libx264", "vp9"]),
        "mode": lambda: rnd.choice(["smart_cq", "target_size", "social", None]),
        "cq": lambda: rnd.choice([rnd.randint(10, 40), str(rnd.randint(10, 40)), 21.7, "21.5", None]),
        "crf": lambda: rnd.choice([rnd.randint(10, 40), "x"]),
        "target_mb": lambda: num(1, 200),
        "audio_bitrate_kbps": lambda: rnd.choice([96, 128, "160", 192.9, "abc", None]),
        "preset": lambda: rnd.choice(["p4", "p7", 5, None]),
    }
    for k, gen in pick.items():
        if rnd.random() < 0.6:
            cfg[k] = gen()
    return cfg


class Captured(Exception):
    pass


def fake_popen(cmd, **_kw):
    for arg in cmd:
        if not isinstance(arg, str):
            raise TypeError(f"expected str, bytes or os.PathLike object, not {type(arg).__name__}")
    raise Captured(json.dumps(cmd))


compressor.subprocess = types.SimpleNamespace(Popen=fake_popen, PIPE=subprocess.PIPE, run=subprocess.run)


def py_compress(case):
    try:
        compressor.compress_video(case["input"], case["output"], case["cfg"], case["duration"])
    except Captured as c:
        cmd = json.loads(str(c))
        cmd[0] = "ffmpeg"
        return cmd
    except Exception as exc:
        return {"error": str(exc)}
    return {"error": "no command"}


def py_enhance(case):
    try:
        return list(enhancer.build_enhancement_filters(case["cfg"], input_path=case["input"]))
    except Exception as exc:
        return {"error": str(exc)}


def py_audio(case):
    try:
        return audio_restorer.build_audio_filters(case["cfg"])
    except Exception as exc:
        return {"error": str(exc)}


def rust(name, cases):
    out = subprocess.run([str(BIN), "check", name], input=("\n".join(json.dumps(c) for c in cases) + "\n").encode(), capture_output=True, check=True)
    return [json.loads(line) for line in out.stdout.decode().splitlines()]


def compare(label, name, cases, python):
    got = rust(name, cases)
    same = 0
    shown = 0
    for case, g in zip(cases, got):
        want = python(case)
        if json.dumps(want) == json.dumps(g):
            same += 1
        elif shown < 6:
            shown += 1
            print(f"{label} differs: {json.dumps(case)[:400]}\n  py {json.dumps(want)[:500]}\n  rs {json.dumps(g)[:500]}")
    print(f"{label}: {same}/{len(cases)} identical")
    return same == len(cases) == len(got)


def main() -> int:
    enh = [{"cfg": enhance_cfg(), "input": rnd.choice(VIDEOS)} for _ in range(1500)]
    aud = [{"cfg": {"audio": audio_part()} if rnd.random() < 0.9 else rnd.choice([{}, {"audio": None}, {"audio": "x"}])} for _ in range(1500)]
    comp = [{"cfg": compress_cfg(), "input": rnd.choice(VIDEOS), "output": "/tmp/vs-out/x_compressed.mp4", "duration": rnd.choice([0.0, 3.4, 61.2, 3600.0])}
            for _ in range(1500)]
    ok = compare("enhance filters", "enhance_filters", enh, py_enhance)
    ok &= compare("audio filters", "audio_filters", aud, py_audio)
    ok &= compare("compress command", "compress_command", comp, py_compress)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
