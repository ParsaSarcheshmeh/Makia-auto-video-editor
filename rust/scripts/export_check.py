#!/usr/bin/env python3
"""Checks the Rust `POST /api/edit/export` route against Python's, live.

Each edit is sent to Python (127.0.0.1:18001) and to the Rust server (127.0.0.1:18000; see media_routes_check.py for
how to start both),
one after the other because both write the same output name. For each it compares the immediate reply (status, body
with the random task id taken out), the progress stream (stages seen, final message without sizes) and the finished
file (streams, duration, and the decoded video frames' md5). Bad bodies must get byte-identical 422 answers.

    python3 rust/scripts/export_check.py
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY, RS = int(os.environ.get("PY_PORT", 18001)), 18000
SRC = str(ROOT / "uploads" / "ui_src_h264.mp4")
OUT = ROOT / "output"


def post(port: int, body) -> tuple[int, bytes]:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/edit/export", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class Socket:
    """The smallest websocket reader that works here: one GET upgrade, then unmasked text frames from the server."""

    def __init__(self, port: int, path: str):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=300)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                       f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        head = b""
        while b"\r\n\r\n" not in head:
            head += self.s.recv(1)
        assert b" 101 " in head.split(b"\r\n")[0], head
        self.buf = b""

    def _take(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.s.recv(65536)
            if not chunk:
                raise EOFError
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def message(self) -> str | None:
        b0, b1 = self._take(2)
        n = b1 & 0x7F
        if n == 126:
            n = int.from_bytes(self._take(2), "big")
        elif n == 127:
            n = int.from_bytes(self._take(8), "big")
        payload = self._take(n)
        op = b0 & 0x0F
        if op == 8:
            return None
        if op == 9:
            # uvicorn closes a socket that does not answer its pings within 20 s.
            mask = os.urandom(4)
            self.s.sendall(bytes([0x8A, 0x80 | len(payload)]) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
        return payload.decode() if op == 1 else self.message()


def run(port: int, edit: dict, task: str):
    ws = Socket(port, f"/ws/progress/{task}")
    status, body = post(port, {**edit, "task_id": task})
    stages, last = [], None
    if status == 200:
        while True:
            m = ws.message()
            if m is None:
                break
            d = json.loads(m)
            if d.get("stage") and (not stages or stages[-1] != d["stage"]):
                stages.append(d["stage"])
            if d.get("done"):
                last = d
                break
    ws.s.close()
    return status, body, stages, last


def describe(path: str) -> dict:
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,sample_rate,channels:format=duration",
                                       "-of", "json", path], capture_output=True, text=True).stdout)
    frames = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-f", "framemd5", "-"], capture_output=True, text=True).stdout
    return {"streams": probe.get("streams"), "duration": round(float(probe["format"]["duration"]), 2),
            "frames": hashlib.md5("\n".join(l for l in frames.splitlines() if not l.startswith("#")).encode()).hexdigest()}


EDITS = [
    {"video_path": SRC},
    {"video_path": SRC, "trim_start": 0.5, "trim_end": 2.8, "volume": 0.5, "fade_in": 0.3, "look": "warm", "rotate": 90, "hflip": True},
    {"video_path": SRC, "cuts": [[1.0, 1.4]], "speed": 1.5, "texts": [{"text": "سلام", "start": 0.2, "end": 1.5, "animation": "pop"}],
     "zooms": [{"start": 0.5, "end": 1.5, "scale": 1.4}], "vfade_out": 0.4, "output": {"format": "webm"}},
    {"video_path": SRC, "mute": True, "playback": "reverse", "freezes": [{"at": 1.0, "duration": 0.5}], "adjust": {"brightness": 0.1, "contrast": 1.2}},
    {"video_path": SRC, "clips": [{"path": SRC, "start": 0, "src_in": 0, "src_out": 2.0}]},
    {"video_path": SRC, "clips": [{"path": SRC, "start": 0, "src_in": 0.2, "src_out": 1.6}, {"path": SRC, "start": 1.4, "src_in": 1.0, "src_out": 3.0}],
     "transition": "fade"},
    {"video_path": SRC, "overlays": [{"kind": "video", "path": SRC, "start": 0.5, "end": 2.0, "x": 0.6, "y": 0.6, "w": 0.3, "h": 0.3, "volume": 0.4}]},
]

BAD = [
    {}, {"video_path": 3}, {"video_path": SRC, "trim_start": "x", "rotate": 90.5, "mute": "maybe", "cuts": [1]},
    {"video_path": SRC, "clips": [{"path": "/etc/passwd"}]}, {"video_path": SRC, "overlays": [{"kind": "image"}]},
    {"video_path": SRC, "tracks": [{"path": "nope.mp3"}]}, {"video_path": "/no/such.mp4"}, b"not json", [1, 2],
    {"video_path": SRC, "crop": {"x": "a"}, "freezes": [{"at": None}], "canvas": 5},
]


def main() -> int:
    bad = 0
    for i, body in enumerate(BAD):
        a, b = post(PY, body), post(RS, body)
        if a != b:
            bad += 1
            print(f"bad body {i}: differs\n  py {a}\n  rs {b}")
    print(f"error replies: {len(BAD) - bad}/{len(BAD)} identical")
    same = 0
    for i, edit in enumerate(EDITS):
        results = {}
        for name, port in (("py", PY), ("rs", RS)):
            status, body, stages, last = run(port, edit, f"chk_{name}_{i}_{os.getpid()}")
            reply = json.loads(body)
            reply.pop("task_id", None)
            info = None
            if last and last.get("stage") == "completed":
                kept = OUT / f"_check_{name}_{Path(last['output_path']).name}"
                os.replace(last["output_path"], kept)
                info = describe(str(kept))
                kept.unlink()
                last = {k: v for k, v in last.items() if k not in ("size_bytes", "task_id")}
            results[name] = (status, reply, stages, last, info)
        if results["py"] == results["rs"]:
            same += 1
        else:
            print(f"edit {i} differs:")
            for k, label in enumerate(("status", "reply", "stages", "last", "file")):
                if results["py"][k] != results["rs"][k]:
                    print(f"  {label}\n    py {results['py'][k]}\n    rs {results['rs'][k]}")
    print(f"exports: {same}/{len(EDITS)} identical")
    return 0 if same == len(EDITS) and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
