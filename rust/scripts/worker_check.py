#!/usr/bin/env python3
"""Checks that the routes the Python helper answers (backend/worker.py, behind the Rust server) answer exactly as the
same app run as its own server did.

Start both first:
    PORT=18000 HOST=127.0.0.1 VS_NO_SEED=1 ./run.sh --serve                                     # Rust + helper
    HOST=127.0.0.1 PORT=18001 VS_NO_SEED=1 <venv python> backend/server.py              # the app on its own

Then:  python3 rust/scripts/worker_check.py

Only safe requests are sent: reads, unknown ids, and broken JSON bodies (which the app refuses before any work starts).
Routes that change things without taking a body (wipe the memory, stop engines, install speech) or load a model onto the
graphics card are left out.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request

RUST = int(os.environ.get("RUST_PORT", 18000))
PY = int(os.environ.get("PY_PORT", 18001))
# Changes something and takes no body: never called here.
UNSAFE = {
    ("DELETE", "/api/auto/memory"), ("DELETE", "/api/auto/voice"), ("POST", "/api/ai/runtime/stop"),
    ("POST", "/api/manual/speech/install"), ("POST", "/api/memory/notes/review"), ("POST", "/api/auto/memory/summarise"),
    # Opening the kids page loads the picture model onto the graphics card, ready for the first drawing.
    ("GET", "/api/kids/status"),
}
VOLATILE = re.compile(r'"(?:ram_free_mb|uptime|elapsed|now|time|updated|checked_at|free_mb|used_mb|vram_[a-z_]+|cpu_[a-z_]+)":\s*[-0-9.e]+')


def call(port: int, method: str, path: str, body: bytes | None = None, ctype: str = "application/json"):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", ctype)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.headers.get("content-type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("content-type", ""), e.read()


def norm(raw: bytes) -> str:
    return VOLATILE.sub('"~":0', raw.decode("utf-8", "replace")).replace(f":{RUST}", ":PORT").replace(f":{PY}", ":PORT")


def main() -> int:
    spec = json.loads(call(PY, "GET", "/openapi.json")[2])
    native = set()
    lib = open(os.path.join(os.path.dirname(__file__), "..", "crates", "server", "src", "lib.rs")).read()
    for m in re.finditer(r'\.route\("([^"]+)",\s*(?:native\()?([^\n]+)', lib):
        for meth in re.findall(r"\b(get|post|put|delete)\(", m.group(2)):
            native.add((meth.upper(), re.sub(r"\{[^}]+\}", "{}", m.group(1))))
    asks = []
    for path, methods in sorted(spec["paths"].items()):
        for method, op in methods.items():
            method = method.upper()
            key = (method, re.sub(r"\{[^}]+\}", "{}", path))
            if key in native or (method, path) in UNSAFE or path.startswith("/internal/"):
                continue
            concrete = re.sub(r"\{[^}]+\}", "no-such-id-0000", path)
            if "requestBody" in op:
                asks.append((method, concrete, b"{not json", "application/json"))
                asks.append((method, concrete, b"[]", "application/json"))
            elif method == "GET":
                asks.append((method, concrete, None, ""))
                params = [p for p in op.get("parameters", []) if p.get("in") == "query"]
                if params:
                    asks.append((method, concrete + "?" + "&".join(f"{p['name']}=/nonexistent/x.mp4" for p in params), None, ""))
            elif "{" in path:
                asks.append((method, concrete, None, ""))
    # Calls only the server itself may make, and things a browser must not reach.
    asks += [("GET", "/internal/ai/runtime", None, ""), ("POST", "/internal/ai/engines-changed", None, ""), ("GET", "/kids", None, "")]
    bad = 0
    for method, path, body, ctype in asks:
        a = call(PY, method, path, body, ctype)
        b = call(RUST, method, path, body, ctype)
        internal = path.startswith("/internal/")
        if internal:
            # The app on its own refuses (no key); behind Rust the path does not exist from outside at all.
            same = a[0] == 403 and b[0] == 404
        else:
            same = (a[0], a[1], norm(a[2])) == (b[0], b[1], norm(b[2]))
        bad += not same
        print(f"{'ok  ' if same else 'DIFF'} {a[0]} {b[0]} {method} {path} {body.decode() if body else ''}")
        if not same:
            print(f"    py {a[1]} {norm(a[2])[:300]}\n    rs {b[1]} {norm(b[2])[:300]}")
    print(f"{len(asks) - bad}/{len(asks)} identical")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
