#!/usr/bin/env python3
"""Checks the Rust export (rust/crates/server/src/editor.rs and compose.rs) against backend/editor.py and compose.py: the
ffmpeg command they build, and the title and subtitle ASS files they write, must be identical.

Edits: one per Auto Edit project in cache/auto (its trim, cuts, zooms, fades, pictures and captions), plus hundreds of
generated ones that switch on every feature in random combinations (crop, turns, looks, effects, custom nodes, canvas,
layers, titles with every animation, freezes, playback modes, every output format, music tracks with ducking ...).
Timelines: generated clip lists for the composer (gaps, ramps, reverse, keyframes, masks, blend modes, transitions).

    python3 rust/scripts/edit_check.py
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
import compose  # noqa: E402
import editor  # noqa: E402
from effects import AUDIO_PRESETS, BLEND_TRANSITIONS, CUT_TRANSITIONS, LOOKS, VIDEO_EFFECTS  # noqa: E402

rnd = random.Random(21)
TMP = Path(tempfile.mkdtemp(prefix="vs-edit-check-"))


def rust_many(name: str, cases):
    out = subprocess.run([str(BIN), "check", name], input=("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n").encode(),
                         capture_output=True, cwd=ROOT, timeout=3600).stdout.decode().splitlines()
    return [json.loads(x) for x in out]


def python_edit(case):
    out = Path(case["out"])
    ass = out.with_suffix(".titles.ass")
    try:
        cmd = editor.build_edit_command(Path(case["video"]), out, case["edit"], case["overlays"], case["duration"], ass, case["tracks"])
    except ValueError as exc:
        return {"error": str(exc)}
    titles = ass.read_text(encoding="utf-8") if ass.exists() else ""
    subs = ass.with_suffix(".subs.ass")
    s = subs.read_text(encoding="utf-8") if subs.exists() else ""
    ass.unlink(missing_ok=True)
    subs.unlink(missing_ok=True)
    return {"cmd": cmd, "titles": titles, "subs": s}


def media():
    vids = sorted(ROOT.glob("uploads/video_*.mp4"))
    land = next((p for p in sorted(ROOT.glob("output/*.mp4")) if editor.probe_media(p)["width"] > editor.probe_media(p)["height"]), None)
    silent = TMP / "silent.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=641x359:r=25:d=6", "-c:v", "libx264", str(silent)], check=True)
    images = sorted(ROOT.glob("cache/auto/auto_*/images/*.png"))[:6] + sorted(ROOT.glob("uploads/*.png"))[:2]
    music = sorted(ROOT.glob("uploads/audio_*.mp3"))[:3]
    return [v for v in [vids[0], vids[5], vids[-1], land, silent] if v], images, music


def r(*opts):
    return rnd.choice(opts)


def random_edit(duration, images, music, captions, preset):
    e = {"trim_start": r(0, 0, 1.5, duration * 0.1, "x"), "trim_end": r(0, duration, duration * 0.8, duration + 5, None), "volume": r(1.0, 0.0, 0.5, 2.5),
         "fade_in": r(0, 0.5, 3), "fade_out": r(0, 1.2), "speed": r(1.0, 1.0, 0.5, 0.3, 2.0, 4.5)}
    if rnd.random() < 0.5:
        e["cuts"] = [[a, a + r(0.02, 0.5, 2.0)] for a in sorted(rnd.uniform(0, duration) for _ in range(rnd.randint(1, 8)))] + [[5, 4], ["bad"], []]
    if rnd.random() < 0.3:
        e["crop"] = {"x": r(0, 5, 10.5), "y": r(0, 3), "w": r(100, 80, 50.5), "h": r(100, 90)}
    e["rotate"] = r(0, 0, 90, 180, 270, -90, 450)
    e["hflip"], e["vflip"] = rnd.random() < 0.2, rnd.random() < 0.1
    if rnd.random() < 0.4:
        e["filters"] = {"brightness": r(0, 0.1, -0.5), "contrast": r(1, 1.3), "saturation": r(1, 0.4, 2), "blur": r(0, 2.5), "grayscale": r(0, 1), "vignette": r(0, 0.6)}
    e["look"] = r(None, *list(LOOKS)[:8])
    e["look_strength"] = r(1.0, 0.5, 0.0)
    if rnd.random() < 0.3:
        e["adjust"] = {"temperature": r(0, 0.5, -0.4), "hue": r(0, 30), "sharpen": r(0, 0.6), "fade": r(0, 0.4)}
    if rnd.random() < 0.3:
        e["effects"] = {k: r(0.3, 0.8) for k in rnd.sample(list(VIDEO_EFFECTS), 2)}
    if rnd.random() < 0.2:
        e["custom_fx"] = [{"type": "bloom", "params": {"amount": 0.4}}, {"type": "duotone", "params": {"amount": 0.6}}]
    e["stabilize"] = rnd.random() < 0.1
    if rnd.random() < 0.35:
        e["canvas"] = {"ratio": r("9:16", "16:9", "1:1", "4:5", "21:9", "nope"), "fit": r("fit", "fill"), "bg": r("blur", "color", "black"), "color": "#123456", "blur": r(0.6, 0.1)}
    e["transition"] = r(None, *CUT_TRANSITIONS)
    e["vfade_in"], e["vfade_out"] = r(0, 0.5), r(0, 1.0)
    e["playback"] = r("normal", "normal", "reverse", "boomerang", "weird")
    if rnd.random() < 0.25:
        e["freezes"] = [{"at": rnd.uniform(0, duration), "duration": r(1.0, 2.5, 0.05)} for _ in range(rnd.randint(1, 3))]
    if rnd.random() < 0.4:
        e["zooms"] = [{"start": a, "end": a + r(0.5, 3.0), "amount": r(0.5, 0.2), "fx": 0.48, "fy": 0.43, "kind": r("shot", "emphasis")} for a in [rnd.uniform(0, duration) for _ in range(3)]]
    if rnd.random() < 0.2:
        e["fx_ranges"] = [{"start": 1, "end": 4, "look": "noir", "effects": {"grain": 0.4}}, {"start": 3, "end": 3.05, "filters": {"blur": 3}}]
    if rnd.random() < 0.3:
        e["audio_fx"] = {"preset": r(*AUDIO_PRESETS), "bass": r(0, 4), "normalize": rnd.random() < 0.5, "pitch": r(0, 3)}
    e["output"] = {"format": r("mp4", "mp4", "webm", "gif", "mp3", "wav", "avi"), "quality": r("high", "medium", "small"), "fps": r(0, 24, 30, None),
                   "resolution": r(None, "720", "1080", 720, "abc")}
    texts = []
    for k in range(rnd.randint(0, 4)):
        texts.append({"text": r("سلام دنیا", "Hello\nworld {x}", "  ", "تایپ کلمه به کلمه اینجا"), "start": rnd.uniform(0, duration), "end": rnd.uniform(0, duration + 2),
                      "x": r(50, 20.5), "y": r(80, 10), "size": r(6, 12.5, 70), "font": r("Lalezar", "Vazirmatn", "Anton", "Comic"), "bold": r(True, False),
                      "outline": r(3, 0, 8), "box": rnd.random() < 0.4, "box_opacity": r(0.85, 0.3), "box_color": r(None, "#ff0000"), "color": r("#ffffff", "#ffe600", "bad"),
                      "anim": r("none", "fade", "pop", "slide_up", "slide_down", "zoom", "spin", "blink", "typewriter")})
    e["texts"] = texts
    if captions and rnd.random() < 0.6:
        e["subtitles"] = {"captions": captions, "preset": preset}
    overlays = []
    for k in range(rnd.randint(0, 3)):
        if images:
            overlays.append({"path": str(r(*images)), "start": rnd.uniform(0, duration), "end": rnd.uniform(0, duration), "x": r(50, 30), "y": r(50, 70), "scale": r(25, 80, 120),
                             "opacity": r(1, 0.7), "rotation": r(0, 15), "hflip": rnd.random() < 0.2, "key_color": r(None, "#00ff00"), "fade_in": r(0, 0.4), "fade_out": r(0, 0.3),
                             "push": r(0, 0.06, -0.04), "push_start": r(None, 1.0), "kind": "image"})
    tracks = []
    for k in range(rnd.randint(0, 2)):
        if music:
            tracks.append({"path": str(r(*music)), "start": r(0, 2.5, duration + 10), "trim_in": r(0, 3), "duration": r(None, 5, 60), "volume": r(1, 0.3), "loop": rnd.random() < 0.3,
                           "duck": rnd.random() < 0.5, "duck_amount": r(0.7, 0.3), "fade_in": r(0, 1), "fade_out": r(0, 2), "speed": r(1, 0.75, 1.25), "fx": {"preset": r(None, "echo")}})
    return e, overlays, tracks


def main() -> None:
    videos, images, music = media()
    probe = {str(v): editor.probe_media(v) for v in videos}
    projects = sorted(ROOT.glob("cache/auto/auto_*/project.json"))
    cases = []
    for f in projects:
        d = json.loads(f.read_text(encoding="utf-8"))
        video = Path(d.get("video") or "")
        if not video.is_file():
            continue
        pe = d.get("edit") or {}
        edit = {"trim_start": pe.get("trimStart", 0), "trim_end": pe.get("trimEnd", 0), "cuts": pe.get("cuts") or [], "zooms": pe.get("zooms") or [],
                "vfade_out": pe.get("vfadeOut", 0), "fade_out": pe.get("fadeOut", 0), "volume": pe.get("volume", 1.0), "output": pe.get("output") or {},
                "subtitles": {"captions": d.get("captions") or [], "preset": d.get("preset") or {}}, "texts": d.get("texts") or []}
        overlays = [o for o in (d.get("overlays") or []) if Path(str(o.get("path"))).is_file()]
        cases.append({"name": f"project {f.parent.name}", "video": str(video), "out": str(TMP / f"{f.parent.name}_edit.mp4"), "edit": edit,
                      "overlays": overlays, "duration": editor.probe_media(video)["duration"], "tracks": []})
    real_caps = json.loads(projects[-1].read_text(encoding="utf-8"))["captions"][:10]
    preset = json.loads((ROOT / "presets" / "default_presets.json").read_text(encoding="utf-8"))[3]
    for n in range(400):
        v = r(*videos)
        dur = probe[str(v)]["duration"]
        e, overlays, tracks = random_edit(dur, images, music, real_caps, preset)
        cases.append({"name": f"generated {n}", "video": str(v), "out": str(TMP / f"g{n}_edit{editor.output_suffix(e)}"), "edit": e, "overlays": overlays, "duration": dur, "tracks": tracks})
    expect = [python_edit(c) for c in cases]
    got = rust_many("build_edit_command", cases)
    bad = []
    for c, a, b in zip(cases, expect, got):
        if a != b:
            bad.append((c, a, b))
    print(f"export commands identical: {len(cases) - len(bad)}/{len(cases)} ({sum(1 for c in cases if c['name'].startswith('project'))} real projects)")
    for c, a, b in bad[:4]:
        if "error" in a or "error" in b:
            print(f"  DIFF {c['name']}: python {a.get('error')} / rust {b.get('error')}")
            continue
        for key in ("titles", "subs"):
            if a[key] != b[key]:
                la, lb = a[key].splitlines(), b[key].splitlines()
                i = next((k for k in range(min(len(la), len(lb))) if la[k] != lb[k]), min(len(la), len(lb)))
                print(f"  DIFF {c['name']} {key} line {i}:\n    py {la[i] if i < len(la) else '<end>'}\n    rs {lb[i] if i < len(lb) else '<end>'}")
        if a["cmd"] != b["cmd"]:
            for i, (x, y) in enumerate(zip(a["cmd"], b["cmd"])):
                if x != y:
                    if len(x) > 300:
                        j = next(k for k in range(min(len(x), len(y))) if x[k] != y[k]) if x[:min(len(x), len(y))] != y[:min(len(x), len(y))] else min(len(x), len(y))
                        print(f"  DIFF {c['name']} arg {i} at char {j}:\n    py ...{x[max(0, j - 120):j + 120]}\n    rs ...{y[max(0, j - 120):j + 120]}")
                    else:
                        print(f"  DIFF {c['name']} arg {i}: py {x!r} rs {y!r}")
                    break
            else:
                print(f"  DIFF {c['name']} lengths {len(a['cmd'])} vs {len(b['cmd'])}: {a['cmd'][-4:]} / {b['cmd'][-4:]}")

    # ── the composer ──
    comp = []
    kinds = list(BLEND_TRANSITIONS) + list(CUT_TRANSITIONS) + [None]
    for n in range(250):
        clips = []
        at = 0.0
        for k in range(rnd.randint(1, 6)):
            v = r(*videos)
            dur = probe[str(v)]["duration"]
            kind = r("video", "video", "video", "image", "freeze")
            path = str(r(*images)) if kind == "image" and images else str(v)
            src_in = r(0, 0, 1.5, dur * 0.3)
            c = {"id": f"c{k}", "path": path, "kind": kind, "track": r(0, 0, 0, 1, 2, "3", "x"), "start": at + r(0, 0, 0.5, -0.3), "src_in": src_in, "src_out": min(dur, src_in + r(1.5, 3, 0.03, 6)),
                 "speed": r(1, 1, 0.5, 2.0), "reverse": rnd.random() < 0.15, "volume": r(1, 0, 0.6), "muted": rnd.random() < 0.1, "fade_in": r(0, 0.3), "fade_out": r(0, 0.5)}
            if rnd.random() < 0.2:
                c["curve"] = [{"at": 0, "speed": 1}, {"at": 0.5, "speed": r(2, 0.3)}, {"at": 1, "speed": 1}]
            if rnd.random() < 0.3:
                c["transform"] = {"x": r(50, 30), "y": r(50, 60), "scale": r(1, 0.6, 1.4), "rotation": r(0, 10), "opacity": r(1, 0.8), "hflip": rnd.random() < 0.3,
                                  "tiltX": r(0, 12, -8), "tiltY": r(0, 25, -25)}
            if rnd.random() < 0.2:
                c["keyframes"] = {"x": [{"t": 0, "v": 30, "ease": "inout"}, {"t": 1, "v": 70, "ease": "out"}], "opacity": [{"t": 0.2, "v": 0, "ease": "in"}, {"t": 1, "v": 1}],
                                  "tiltY": [{"t": 0, "v": 20, "ease": "out"}, {"t": 1, "v": 0, "ease": "inout"}]}
            if rnd.random() < 0.15:
                c["mask"] = {"shape": r("circle", "rect", "heart"), "feather": 8, "w": 50, "h": 60}
            if rnd.random() < 0.25:
                c["blend"] = r("multiply", "screen", "overlay", "add", "normal")
            if rnd.random() < 0.4:
                c["transition"] = {"type": r(*kinds), "duration": r(0.5, 1.0, 0.05)}
            if rnd.random() < 0.2:
                c["filters"], c["look"], c["adjust"] = {"contrast": 1.2}, r("vivid", None), {"hue": 20}
            clips.append(c)
            at = c["start"] + compose.clip_length(c) + r(0, 0, 0, 1.0)
        comp.append({"name": f"timeline {n}", "clips": clips, "out": str(TMP / f"t{n}_main.mkv")})
    exp = []
    for c in comp:
        clips = c["clips"]
        try:
            w, h, fps = compose.canvas_for(clips)
            cmd, total, scratch = compose.build_command(clips, Path(c["out"]), w, h, fps)
            exp.append({"cmd": cmd, "total": total, "size": [w, h, fps], "plain": compose.is_plain(clips), "masks": [p.name for p in scratch]})
            for p in scratch:
                p.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001
            exp.append({"error": str(exc)})
    got = rust_many("compose_build", comp)
    cbad = [(c, a, b) for c, a, b in zip(comp, exp, got) if a != b]
    print(f"composer commands identical: {len(comp) - len(cbad)}/{len(comp)}")
    for c, a, b in cbad[:3]:
        for key in ("total", "size", "plain", "masks", "error"):
            if a.get(key) != b.get(key):
                print(f"  DIFF {c['name']} {key}: py {a.get(key)} rs {b.get(key)}")
        for i, (x, y) in enumerate(zip(a.get("cmd", []), b.get("cmd", []))):
            if x != y:
                j = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
                print(f"  DIFF {c['name']} arg {i} at {j}:\n    py ...{x[max(0, j - 150):j + 150]}\n    rs ...{y[max(0, j - 150):j + 150]}")
                break
    sys.exit(1 if bad or cbad else 0)


if __name__ == "__main__":
    main()
