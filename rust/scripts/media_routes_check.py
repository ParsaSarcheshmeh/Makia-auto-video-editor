#!/usr/bin/env python3
"""Live check of the media routes ported to Rust, against Python, through real HTTP.

Python answers on 127.0.0.1:$PY_PORT (default 18001), the Rust server on 127.0.0.1:18000. Start both first (the Python app on its own is kept for these comparisons only; the studio itself never runs it):
    HOST=127.0.0.1 PORT=18001 VS_NO_SEED=1 <venv python> backend/server.py
    PORT=18000 HOST=127.0.0.1 VS_NO_SEED=1 ./run.sh --serve
Each request goes to both; their replies must be identical once random parts (task ids, random file names) are set aside, and the
files they make must decode to the same picture and sound:

    POST /api/frame, /api/media/extract-audio, /api/media/proxy, /api/analyze, /api/quality/analyze,
         /api/quality/preview, /api/quality/enhance, /api/compression/run, /api/audio/preview
    GET  /api/audio/capabilities

Jobs that write the same output name run one after the other, and each result is moved aside before the other
side's run.

    python3 rust/scripts/media_routes_check.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY, RS = int(os.environ.get("PY_PORT", 18001)), 18000
SRC = str(ROOT / "uploads" / "ui_src_h264.mp4")
PHONE = str(sorted((ROOT / "uploads").glob("video_*.mp4"))[0])
OUT = ROOT / "output"
spec = importlib.util.spec_from_file_location("export_check", ROOT / "rust" / "scripts" / "export_check.py")
ec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ec)


def call(port: int, method: str, path: str, body=None) -> tuple[int, bytes]:
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def layout(path: str) -> str:
    """Streams and length, for outputs ffmpeg itself does not make the same twice (x264 with a bit rate cap, and the
    RNNoise + loudnorm sound chain, give different bits on every run of the very same command)."""
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,sample_rate,channels:format=duration",
                                       "-of", "json", path], capture_output=True, text=True).stdout)
    return json.dumps([probe.get("streams"), round(float(probe["format"]["duration"]), 1)])


def decoded(path: str, kind: str) -> str:
    args = ["-map", "0:v:0", "-f", "framemd5"] if kind == "v" else ["-map", "0:a:0", "-f", "md5"]
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, *args, "-"], capture_output=True, text=True).stdout
    return hashlib.md5("\n".join(l for l in out.splitlines() if not l.startswith("#")).encode()).hexdigest()


COUNT = [0]


def task(port: int, path: str, body: dict, name: str):
    """Starts a background job and follows its socket to the end: (status, reply, stages, final message). Each job
    gets its own id: a socket opened on a finished task's id is first sent that task's last message."""
    COUNT[0] += 1
    name = f"{name}_{os.getpid()}_{COUNT[0]}"
    ws = ec.Socket(port, f"/ws/progress/{name}")
    status, raw = call(port, "POST", path, {**body, "task_id": name})
    stages, last = [], None
    if status == 200:
        while True:
            m = ws.message()
            if m is None:
                break
            d = json.loads(m)
            if d.get("stage") and (not stages or stages[-1] != d["stage"]):
                stages.append(d["stage"])
            # Some jobs send two "done" messages (render: "burning" done, then "completed"); follow to the end.
            if d.get("done") and d.get("stage") in ("completed", "error"):
                last = d
                break
    ws.s.close()
    return status, json.loads(raw), stages, last


ok_all = True


def report(label: str, same: bool, py=None, rs=None):
    global ok_all
    ok_all &= same
    print(f"{'ok  ' if same else 'DIFF'} {label}")
    if not same:
        # Show where they part, not just how they start.
        a, b = json.dumps(py, ensure_ascii=False, default=str), json.dumps(rs, ensure_ascii=False, default=str)
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        print(f"    first difference at character {at} of {len(a)} / {len(b)}")
        print(f"    py ...{a[max(0, at - 300):at + 300]}\n    rs ...{b[max(0, at - 300):at + 300]}")


def plain(label: str, method: str, path: str, bodies):
    for i, b in enumerate(bodies):
        a, r = call(PY, method, path, b), call(RS, method, path, b)
        mask = lambda x: (x[0], re.sub(rb"task_[a-z]+_[0-9a-f]{8}", b"task_X", x[1]))
        report(f"{label} #{i}", mask(a) == mask(r), a, r)


def main() -> int:
    plain("capabilities", "GET", "/api/audio/capabilities", [None])
    bad = [{}, {"video_path": 5}, {"video_path": "/etc/passwd"}, {"video_path": SRC, "config": "x"}, b"[1]"]
    for path in ("/api/frame", "/api/media/extract-audio", "/api/media/proxy", "/api/analyze", "/api/quality/analyze", "/api/quality/preview",
                 "/api/quality/enhance", "/api/compression/run", "/api/audio/preview"):
        plain(f"refusals {path}", "POST", path, bad)

    # Frame grab: same name, so one after the other.
    for t in (0.0, 1.234, 99.0, -3):
        res = {}
        for name, port in (("py", PY), ("rs", RS)):
            status, raw = call(port, "POST", "/api/frame", {"video_path": SRC, "time": t})
            body = json.loads(raw)
            if status == 200:
                body["md5"] = decoded(body["output_path"], "v")
                os.unlink(body["output_path"])
            res[name] = (status, body)
        report(f"frame t={t}", res["py"] == res["rs"], res["py"], res["rs"])

    # Sound taken out: random names, compare the rest and the decoded sound.
    for body in ({"path": SRC}, {"path": SRC, "start": 0.5, "end": 2.0}, {"path": SRC, "start": 2.0, "end": 1.0}):
        res = {}
        for name, port in (("py", PY), ("rs", RS)):
            status, raw = call(port, "POST", "/api/media/extract-audio", body)
            b = json.loads(raw)
            if status == 200:
                b["md5"] = decoded(b["path"], "a")
                os.unlink(b["path"])
                b["name"] = re.sub(r"_[0-9a-f]{5}\.m4a$", "_X.m4a", b["name"])
                b["path"] = b["url"] = None
            res[name] = (status, b)
        report(f"extract-audio {body}", res["py"] == res["rs"], res["py"], res["rs"])

    # Preview copies: a fresh copy of the phone video for each side (the key depends on the path).
    for name, port in (("py", PY), ("rs", RS)):
        copy = OUT / f"_proxy_check_{name}.mp4"
        shutil.copy(PHONE, copy)
    states = {}
    for name, port in (("py", PY), ("rs", RS)):
        seen = []
        for _ in range(240):
            _, raw = call(port, "POST", "/api/media/proxy", {"path": str(OUT / f"_proxy_check_{name}.mp4")})
            b = json.loads(raw)
            if not seen or seen[-1] != b["state"]:
                seen.append(b["state"])
            if b["state"] in ("ready", "failed", "native"):
                break
            time.sleep(0.5)
        frames = decoded(b["path"], "v") if b.get("path") else None
        states[name] = (seen, frames)
        if b.get("path"):
            os.unlink(b["path"])
        os.unlink(OUT / f"_proxy_check_{name}.mp4")
    report("proxy states and frames", states["py"] == states["rs"], states["py"], states["rs"])

    for body in ({"video_path": SRC}, {"video_path": PHONE, "pad": 0.3, "min_silence": 0.3, "silence_db": -40}):
        res = {name: task(port, "/api/analyze", body, f"chk_an_{name}_{os.getpid()}") for name, port in (("py", PY), ("rs", RS))}
        for v in res.values():
            v[1].pop("task_id", None)
            if v[3]:
                v[3].pop("task_id", None)
        report(f"analyze {body}", res["py"] == res["rs"], res["py"], res["rs"])

    for path in (SRC, PHONE):
        a, r = call(PY, "POST", "/api/quality/analyze", {"video_path": path}), call(RS, "POST", "/api/quality/analyze", {"video_path": path})
        report(f"quality analyze {Path(path).name}", a == r, a, r)

    full = {"deblock": {"enabled": True}, "denoise": {"enabled": True}, "sharpen": {"enabled": True, "strength": 0.3},
            "color_grade": {"enabled": True, "contrast": 1.1}, "upscale": {"enabled": True, "target_width": 720, "target_height": 1280},
            "audio": {"enabled": True, "denoise": True, "loudnorm": True, "compressor": True}}
    for cfg, ts in ((full, 1.0), ({}, 0.5), ({"audio": {"enabled": True, "loudnorm": True}}, 9.0)):
        res = {}
        for name, port in (("py", PY), ("rs", RS)):
            status, raw = call(port, "POST", "/api/quality/preview", {"video_path": SRC, "config": cfg, "timestamp_sec": ts})
            b = json.loads(raw)
            if status == 200:
                b["md5"] = decoded(b["preview_path"], "v")
                b["preview_path"] = b["preview_url"] = None
            res[name] = (status, b)
        res = {k: json.loads(re.sub(r"ab_preview_[0-9a-f]{6}", "ab_preview_X", json.dumps(v))) for k, v in res.items()}
        report(f"quality preview ts={ts}", res["py"] == res["rs"], res["py"], res["rs"])

    for cfg, label in ((full, "enhanced"), ({"audio": {"enabled": True, "denoise": True, "denoise_engine": "classic"}}, "denoised"),
                       ({"sharpen": {"enabled": True}}, "sharpened"), ({"deblock": "x"}, "nonsense")):
        res = {}
        for name, port in (("py", PY), ("rs", RS)):
            status, reply, stages, last = task(port, "/api/quality/enhance", {"video_path": SRC, "config": cfg, "label": label}, f"chk_enh_{name}_{os.getpid()}")
            reply.pop("task_id", None)
            if last:
                last.pop("task_id", None)
                if last.get("stage") == "completed":
                    last["v"] = decoded(last["output_path"], "v")
                    last["a"] = layout(last["output_path"]) if (cfg.get("audio") or {}).get("enabled") else decoded(last["output_path"], "a")
                    os.unlink(last["output_path"])
            res[name] = (status, reply, stages, last)
        report(f"enhance {label}", res["py"] == res["rs"], res["py"], res["rs"])

    for cfg in ({"codec": "h264", "cq": 28}, {"codec": "libx264", "mode": "target_size", "target_mb": 0.2}, {"codec": "hevc", "audio_bitrate_kbps": "1.5"}):
        res = {}
        for name, port in (("py", PY), ("rs", RS)):
            status, reply, stages, last = task(port, "/api/compression/run", {"video_path": SRC, "config": cfg}, f"chk_comp_{name}_{os.getpid()}")
            reply.pop("task_id", None)
            if last:
                last.pop("task_id", None)
                if last.get("stage") == "completed":
                    last["v"] = layout(last["output_path"]) if cfg.get("mode") == "target_size" else decoded(last["output_path"], "v")
                    last.pop("size_bytes") if cfg.get("mode") == "target_size" else None
                    os.unlink(last["output_path"])
            res[name] = (status, reply, stages, last)
        report(f"compress {cfg}", res["py"] == res["rs"], res["py"], res["rs"])

    for body in ({"video_path": SRC, "config": full}, {"video_path": SRC, "config": {"audio": {"enabled": True, "highpass_hz": 120}}, "start_sec": 0.2, "duration_sec": 50},
                 {"video_path": SRC, "config": {"audio": {"enabled": True, "denoise_strength": None}}}):
        res = {}
        for name, port in (("py", PY), ("rs", RS)):
            status, raw = call(port, "POST", "/api/audio/preview", body)
            try:
                b = json.loads(raw)
            except ValueError:
                b = raw.decode()
            if status == 200:
                b["md5"] = layout(b["preview_path"])
                b["preview_path"] = b["preview_url"] = None
            res[name] = (status, b)
        report(f"audio preview {json.dumps(body)[:80]}", res["py"] == res["rs"], res["py"], res["rs"])
    # Captions out: SRT / WebVTT / ASS text, then a real burn.
    real = []
    for f in sorted((ROOT / "cache" / "auto").glob("*/captions.json"))[:6]:
        real.extend(json.loads(f.read_text(encoding="utf-8"))[:12])
    odd = [{"start": -1.25, "end": 0.5, "text": "neg"}, {"start": "2.5", "end": "x", "text": "bad end"}, {"start": None, "end": 3}, {"end": 4.0, "text": 0},
           {"start": True, "end": 3661.999, "text": ["a"]}, {"start": 59.9996, "end": 60.0004, "text": "line\r\nbreak"}]
    _, raw = call(PY, "GET", "/api/presets")
    presets = json.loads(raw)
    exports = [{"captions": real, "format": fmt} for fmt in ("srt", "vtt", "ass")]
    exports += [{"captions": odd, "format": fmt} for fmt in ("srt", "vtt", "ass")]
    exports += [{"captions": real[:8], "format": "ass", "preset": presets[i % len(presets)], "video_path": vp} for i, vp in enumerate([SRC, PHONE, "/etc/passwd", "", None])]
    exports += [{"captions": [{"start": "nan", "end": 1}], "format": "srt"}, {"captions": real[:2], "format": "pdf"}, {"captions": "x"}, {"format": "srt"}]
    plain("export", "POST", "/api/export", exports)
    for i, preset in enumerate(presets[:3] + [{}]):
        res = {}
        for name, port in (("py", PY), ("rs", RS)):
            status, reply, stages, last = task(port, "/api/render", {"video_path": SRC, "captions": real[:10], "preset": preset}, f"chk_render_{name}")
            if status == 200:
                reply["ass"] = Path(reply.pop("ass_path")).read_text(encoding="utf-8")
                reply.pop("task_id")
            if last:
                last.pop("task_id", None)
                if last.get("stage") == "completed":
                    last["v"] = decoded(last["output_path"], "v")
                    last.pop("size_bytes")
                    os.unlink(last["output_path"])
            res[name] = (status, reply, stages, last)
        report(f"render preset #{i}", res["py"] == res["rs"], res["py"], res["rs"])
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
