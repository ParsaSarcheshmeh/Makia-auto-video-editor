#!/usr/bin/env python3
"""Live check of the AI hub routes ported to Rust (rust/crates/server/src/ai/), against Python, through real HTTP.

Python on 127.0.0.1:$PY_PORT (default 18001), Rust on 127.0.0.1:18000. Start both first (the Python app on its own is kept for these comparisons only; the studio itself never runs it):
    HOST=127.0.0.1 PORT=18001 VS_NO_SEED=1 <venv python> backend/server.py
    PORT=18000 HOST=127.0.0.1 VS_NO_SEED=1 ./run.sh --serve
Each side reports its own engines (Rust asks its Python helper), so no engine may be running while this runs.

Both servers work on the studio's real ai_settings.json and model folder. So the file is saved before and put back
after every sequence (and at the end, whatever happens), and nothing here downloads or deletes a real model: model
routes are checked with unknown ids and on the read side only.

What must be identical: the overview and model status (live numbers such as free memory taken out), setup plans for
several languages, the fixed lists, and for a scripted sequence of provider / route / preference changes every reply
and the settings file left behind (random ids and keys masked).

    python3 rust/scripts/ai_check.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY, RS = int(os.environ.get("PY_PORT", 18001)), 18000
SETTINGS = ROOT / "ai_settings.json"
ok_all = True


def call(port: int, method: str, path: str, body=None) -> tuple[int, object]:
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw, code = r.read(), r.status
    except urllib.error.HTTPError as e:
        raw, code = e.read(), e.code
    try:
        return code, json.loads(raw)
    except ValueError:
        return code, raw.decode(errors="replace")


VOLATILE = {"vram_free_mb", "ram_free_mb", "ms", "disk_free_gb", "speed", "placement"}


def scrub(v):
    """Takes out what changes from one second to the next, and masks random ids and keys. API keys are never shown:
    the settings file holds real ones, and a difference is printed."""
    if isinstance(v, dict):
        return {k: ("<key>" if k == "api_key" and x else scrub(x)) for k, x in v.items() if k not in VOLATILE}
    if isinstance(v, (list, tuple)):
        return [scrub(x) for x in v]
    if isinstance(v, str):
        v = re.sub(r"\bp_[0-9a-f]{8}\b", "p_X", v)
        # Each test server names its own port in the gateway address (in use both say the studio's port).
        v = re.sub(r":(18000|18001|8000|8001)/ai/v1$", ":PORT/ai/v1", v)
        return re.sub(r"\bvs-[A-Za-z0-9_-]{32}\b", "vs-KEY", v)
    return v


def report(label: str, a, b) -> None:
    global ok_all
    same = a == b
    ok_all &= same
    print(f"{'ok  ' if same else 'DIFF'} {label}")
    if not same:
        x, y = json.dumps(a, ensure_ascii=False, default=str), json.dumps(b, ensure_ascii=False, default=str)
        at = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
        print(f"    first difference at {at} of {len(x)} / {len(y)}\n    py ...{x[max(0, at - 250):at + 250]}\n    rs ...{y[max(0, at - 250):at + 250]}")


def both(label: str, method: str, path: str, body=None) -> None:
    report(label, scrub(call(PY, method, path, body)), scrub(call(RS, method, path, body)))


SEQUENCE = [
    ("POST", "/api/ai/providers", {"name": "Home box", "base_url": "192.168.1.50:8080", "api_key": "sk-1234567890abcd", "headers": {"X-Team": "a"}}),
    ("POST", "/api/ai/providers", {"name": "Music", "protocol": "acestep", "base_url": "http://10.0.0.9:8085/", "timeout": 4000}),
    ("POST", "/api/ai/providers", {"name": "Pics", "protocol": "a1111", "base_url": "https://pics.example.com/sd/", "timeout": "nan", "notes": "x" * 400}),
    ("POST", "/api/ai/providers", {"name": "", "base_url": "http://h"}),
    ("POST", "/api/ai/providers", {"name": "Bad", "base_url": "ftp://h"}),
    ("POST", "/api/ai/providers", {"name": "Bad", "base_url": "http://u:p@h"}),
    ("POST", "/api/ai/providers", {"name": "Bad", "base_url": "http://h:70000"}),
    ("POST", "/api/ai/providers", {"name": "Bad", "base_url": "http://h", "headers": {"bad header": "x"}}),
    ("POST", "/api/ai/providers", {"name": "Bad", "base_url": "http://h", "headers": {"X": 5}}),
    ("POST", "/api/ai/providers", {"name": "Bad", "protocol": "grpc", "base_url": "http://h"}),
    ("POST", "/api/ai/providers", {"name": "Bad", "base_url": "http://h", "api_key": "a\nb"}),
    ("POST", "/api/ai/providers", {"name": "y" * 61, "base_url": "http://h"}),
    ("POST", "/api/ai/providers", {"name": "Bad", "base_url": "http://h", "timeout": "soon"}),
    ("POST", "/api/ai/providers", b"not json"),
    ("POST", "/api/ai/providers/test", {"base_url": "ftp://x"}),
    ("POST", "/api/ai/providers/test", {"name": "Nobody", "base_url": "http://127.0.0.1:9"}),
    ("POST", "/api/ai/providers/test", {"name": "Wrong", "protocol": "acestep", "base_url": "http://127.0.0.1:9"}),
    ("POST", "/api/ai/providers/test", {"name": "Odd", "protocol": "zzz", "base_url": "http://127.0.0.1:9"}),
    ("PUT", "/api/ai/routes/verify", {"source": "provider", "provider_id": "FIRST", "model": "gemma"}),
    ("PUT", "/api/ai/routes/music", {"source": "provider", "provider_id": "FIRST"}),
    ("PUT", "/api/ai/routes/music", {"source": "provider", "provider_id": "SECOND"}),
    ("PUT", "/api/ai/routes/translate", {"source": "auto", "fallback": "FIRST", "model": "m" * 300}),
    ("PUT", "/api/ai/routes/translate", {"source": "auto", "fallback": "SECOND"}),
    ("PUT", "/api/ai/routes/nope", {"source": "auto"}),
    ("PUT", "/api/ai/routes/verify", {"source": "sideways"}),
    ("PUT", "/api/ai/routes/vision", {"source": "local", "local_model": "gemma-4-e4b-qat"}),
    ("PUT", "/api/ai/providers/FIRST", {"name": "Home box 2", "api_key": "short"}),
    ("PUT", "/api/ai/providers/p_00000000", {"name": "Gone"}),
    ("PUT", "/api/ai/prefs", {"keep_alive_min": 500}),
    ("PUT", "/api/ai/prefs", {"keep_alive_min": "7"}),
    ("PUT", "/api/ai/prefs", {"serve_enabled": True}),
    ("PUT", "/api/ai/prefs", {"rotate_serve_key": True, "keep_alive_min": -3}),
    ("GET", "/api/ai/overview", None),
    ("DELETE", "/api/ai/providers/FIRST", None),
    ("PUT", "/api/ai/prefs", {"serve_enabled": False}),
    ("GET", "/api/ai/overview", None),
]


def run_sequence(port: int, original: bytes) -> list:
    """Runs SEQUENCE on one server from the original settings; returns the replies and the file it leaves."""
    SETTINGS.write_bytes(original)
    ids: list = []
    out = []
    for method, path, body in SEQUENCE:
        for i, name in enumerate(("FIRST", "SECOND")):
            if i < len(ids):
                path = path.replace(name, ids[i])
        out.append(call(port, method, path, body))
        code, reply = out[-1]
        if path == "/api/ai/providers" and code == 200 and isinstance(reply, dict):
            ids.append(reply["id"])
    left = json.loads(SETTINGS.read_text(encoding="utf-8"))
    out.append(("file", left))
    out.append(("mode", oct(SETTINGS.stat().st_mode & 0o777)))
    return scrub(out)


def main() -> int:
    original = SETTINGS.read_bytes() if SETTINGS.exists() else None
    try:
        for path in ("/api/ai/languages", "/api/ai/ideas/platforms", "/api/ai/music/moods", "/api/ai/hf/sections", "/api/ai/hf/installed",
                     "/api/ai/models", "/api/ai/overview", "/api/setup/plan", "/api/setup/plan?language=fa", "/api/setup/plan?language=fa-IR",
                     "/api/setup/plan?language=%3Cscript%3E"):
            both(f"GET {path}", "GET", path)
        for method, path, body in [("POST", "/api/ai/models/zzz-unknown/install", None), ("POST", "/api/ai/models/custom:x.gguf/install", None),
                                   ("POST", "/api/ai/models/zzz-unknown/cancel", None), ("DELETE", "/api/ai/models/zzz-unknown", None),
                                   ("DELETE", "/api/ai/hf/install?repo=nobody/nothing", None), ("DELETE", "/api/ai/hf/install", None),
                                   ("POST", "/api/setup/install", {"ids": ["zzz-a", "zzz-b"]}), ("POST", "/api/setup/install", {"ids": [1, 2]}),
                                   ("POST", "/api/setup/install", {}), ("POST", "/api/setup/stop", None), ("PUT", "/api/ai/prefs", {"keep_alive_min": 1.5}),
                                   ("PUT", "/api/ai/routes/verify", {"source": 5})]:
            both(f"{method} {path} {json.dumps(body)[:60]}", method, path, body)
        if original is not None:
            a, b = run_sequence(PY, original), run_sequence(RS, original)
            for i, (x, y) in enumerate(zip(a, b)):
                label = SEQUENCE[i][:2] if i < len(SEQUENCE) else (x[0],)
                report(f"sequence {i}: {' '.join(map(str, label))}", x, y)
    finally:
        if original is not None:
            SETTINGS.write_bytes(original)
            os.chmod(SETTINGS, 0o600)
    print("all same" if ok_all else "differences found")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
