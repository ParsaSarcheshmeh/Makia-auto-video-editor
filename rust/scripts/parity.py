#!/usr/bin/env python3
"""Parity check: the Rust front door must answer exactly like the Python server it replaces.

Sends the same requests to both and compares status, the headers that matter and the body bytes. Run with both servers up:

    python3 rust/scripts/parity.py --python http://127.0.0.1:8000 --rust http://127.0.0.1:18000 [--lan 192.168.1.20]

`--lan` is this computer's home-network address: requests to it come from a non-loopback address, so they test the guest
path (sharing switch, family PIN) through both servers. Known, deliberate differences (better file types for .ts/.ass,
caching headers on the built page) are listed in ALLOWED and do not fail the check. Exit status 1 when anything differs.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote

import httpx

ROOT = Path(__file__).resolve().parents[2]
COMPARE_HEADERS = ("content-type", "content-length", "content-range", "accept-ranges")
failures: list[str] = []
passes = 0


def show(b: bytes) -> str:
    return f"{len(b)} B sha {hashlib.sha256(b).hexdigest()[:12]}"


def same(name: str, a: httpx.Response, b: httpx.Response, headers=COMPARE_HEADERS, body=True, json_body=False) -> None:
    global passes
    diffs = []
    if a.status_code != b.status_code:
        diffs.append(f"status {a.status_code} vs {b.status_code}")
    for h in headers:
        if a.headers.get(h) != b.headers.get(h):
            diffs.append(f"{h}: {a.headers.get(h)!r} vs {b.headers.get(h)!r}")
    if body:
        if json_body:
            try:
                ja, jb = a.json(), b.json()
            except ValueError:
                ja, jb = a.content, b.content
            if ja != jb:
                diffs.append(f"json {str(ja)[:160]} vs {str(jb)[:160]}")
        elif a.content != b.content:
            diffs.append(f"body {show(a.content)} vs {show(b.content)}")
    if diffs:
        failures.append(f"{name}: " + "; ".join(diffs))
        print(f"  DIFF {name}: " + "; ".join(diffs))
    else:
        passes += 1
        print(f"  same {name} ({a.status_code}, {show(a.content)})")


def media_url(path: Path | str) -> str:
    return quote(str(path), safe="")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default="http://127.0.0.1:8000")
    ap.add_argument("--rust", default="http://127.0.0.1:18000")
    ap.add_argument("--lan", default="")
    args = ap.parse_args()
    py = httpx.Client(base_url=args.python, timeout=120, trust_env=False)
    rs = httpx.Client(base_url=args.rust, timeout=120, trust_env=False)

    def both(name, method, url, **kw):
        same(name, py.request(method, url, **kw), rs.request(method, url, **kw), **{k: v for k, v in kw.items() if False})

    def pair(method, url, **kw):
        return py.request(method, url, **kw), rs.request(method, url, **kw)

    print("built page and static folders")
    index = py.get("/").text
    asset = next(part.split('"')[0] for part in index.split('src="')[1:] if part.startswith("/assets/"))
    for url in ["/", "/index.html", asset, "/favicon.svg", "/no-such-page", "/assets/nope.js"]:
        same(f"GET {url}", *pair("GET", url))
    out_file = next(ROOT.glob("output/*.mp4"))
    font = next(ROOT.glob("fonts/*.ttf"))
    cache_file = next((ROOT / "cache" / "proxies").glob("*.mp4"), None) or next((ROOT / "cache").rglob("*.jpg"))
    for url in [f"/api/output/{quote(out_file.name)}", f"/api/fonts/{quote(font.name)}",
                f"/api/cache/{quote(str(cache_file.relative_to(ROOT / 'cache')))}", "/api/output/missing.mp4", "/api/output/../settings.json"]:
        same(f"GET {url}", *pair("GET", url))
    same("range on /api/output", *pair("GET", f"/api/output/{quote(out_file.name)}", headers={"Range": "bytes=100-299"}))

    print("streaming")
    video = sorted(ROOT.glob("uploads/video_*.mp4"))[0]
    s = f"/api/media/stream?path={media_url(video)}"
    same("stream whole file", *pair("GET", s))
    for rng in ["bytes=0-99", "bytes=1000-", "bytes=-500", "bytes=0-0", "bytes=999999999999-"]:
        same(f"stream Range {rng}", *pair("GET", s, headers={"Range": rng}), headers=COMPARE_HEADERS)
    same("stream HEAD", *pair("HEAD", s), body=False)
    for label, p in [("missing path", None), ("empty", ""), ("outside", "/etc/passwd"), ("not found", str(ROOT / "uploads" / "nope.mp4")),
                     ("not media", str(ROOT / "README.md")), ("hidden", str(Path.home() / ".bashrc")), ("relative", "uploads/" + video.name),
                     ("climb", str(ROOT / "uploads" / ".." / "settings.json"))]:
        url = "/api/media/stream" + ("" if p is None else f"?path={media_url(p)}")
        a, b = pair("GET", url)
        if p is None:
            # FastAPI's own 422 for a missing query parameter has a long body; only the status is compared.
            same(f"stream {label}", a, b, headers=(), body=False)
        else:
            same(f"stream {label}", a, b, headers=("content-type",), json_body=True)

    print("bad requests (FastAPI's exact 422s)")
    for url in ["/api/media/stream", "/api/media/thumb?path=x&height=abc", "/api/media/thumb?path=x&t=zz&height=1.5", "/api/media/thumb?path=x&height=96.0",
                "/api/media/filmstrip", "/api/media/filmstrip?path=x&count=a&height=b"]:
        same(f"GET {url}", *pair("GET", url), headers=("content-type",), json_body=True)
    for label, body in [("no body", b""), ("{}", b"{}"), ("path 5", b'{"path": 5}'), ("bad json", b"{x")]:
        a, b = pair("POST", "/api/media/info", content=body, headers={"content-type": "application/json"})
        same(f"info {label}", a, b, headers=("content-type",), json_body=label != "bad json", body=label != "bad json")

    print("media info")
    for v in sorted(ROOT.glob("uploads/video_*.mp4"))[:6] + [out_file] + sorted(ROOT.glob("uploads/audio_*.mp3"))[:1] + sorted(ROOT.glob("uploads/*.png"))[:1]:
        same(f"info {v.name}", *pair("POST", "/api/media/info", json={"path": str(v)}), headers=("content-type",), json_body=True)
    same("info outside", *pair("POST", "/api/media/info", json={"path": "/etc/passwd"}), headers=("content-type",), json_body=True)

    print("thumbnails and filmstrips (each made fresh by each server, then compared)")
    for name, url, folder in [
        ("thumb", f"/api/media/thumb?path={media_url(video)}&t=3.37&height=120", "thumbs"),
        ("thumb default", f"/api/media/thumb?path={media_url(video)}", "thumbs"),
        ("filmstrip", f"/api/media/filmstrip?path={media_url(video)}&count=13&height=50", "filmstrips"),
    ]:
        made = []
        for client in (py, rs):
            before = set((ROOT / "cache" / folder).glob(f"{video.stem}_*"))
            r = client.get(url)
            after = set((ROOT / "cache" / folder).glob(f"{video.stem}_*"))
            made.append(r)
            for f in after - before:
                f.unlink()
        same(name, made[0], made[1], headers=("content-type", "cache-control"))
    same("thumb outside", *pair("GET", "/api/media/thumb?path=%2Fetc%2Fpasswd"), headers=("content-type",), json_body=True)

    print("presets, drafts, emojis, files (A2)")
    for url in ["/api/presets", "/api/presets/shifting_box_solar_yellow", "/api/presets/nope", "/api/emojis/catalog", "/api/outputs",
                "/api/library/audio", "/api/drafts", "/api/drafts/d_0000000000", "/api/drafts/../../x", "/api/system/encoders"]:
        same(f"GET {url}", *pair("GET", url), headers=("content-type",), json_body=True)
    caps = {"captions": [{"text": "x", "words": [{"text": "سلام"}, {"text": "پول"}]}, {"text": "y", "words": [{"text": "money!", "emoji": ""}, {"text": "fire"}]},
                         {"text": "z", "words": []}, {"text": "w"}]}
    same("emojis auto", *pair("POST", "/api/emojis/auto", json=caps), headers=("content-type",), json_body=True)
    same("emojis auto bad body", *pair("POST", "/api/emojis/auto", json={"x": 1}), headers=("content-type",), json_body=True)
    for body in [{"path": str(video)}, {"path": "/etc/passwd"}, {}]:
        same(f"load-local {str(body)[:40]}", *pair("POST", "/api/load-local", json=body), headers=("content-type",), json_body=True)
    # A preset saved through one server is read the same through the other, and deleted through the other.
    sloppy = {"preset": {"name": "Parity", "id": "parity_test_preset", "font_size": "61", "max_words_per_line": "3.9", "box_enabled": "yes", "extra": [1, "a"]}}
    a = py.post("/api/presets", json=sloppy).json()
    b = rs.post("/api/presets", json=sloppy).json()
    ok = a == b
    print(f"  {'same' if ok else 'DIFF'} preset save (typed and completed the same)")
    if not ok:
        failures.append(f"preset save: {[(k, a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)][:5]}")
    same("preset read back", *pair("GET", "/api/presets/parity_test_preset"), headers=("content-type",), json_body=True)
    same("bad preset body", *pair("POST", "/api/presets", content=b"[1,2]", headers={"content-type": "application/json"}), headers=("content-type",), json_body=True)
    r = rs.delete("/api/presets/parity_test_preset")
    gone = py.get("/api/presets/parity_test_preset").status_code == 404
    print(f"  {'same' if r.status_code == 200 and gone else 'DIFF'} preset deleted through Rust is gone for Python")
    if not (r.status_code == 200 and gone):
        failures.append("preset delete")
    same("delete missing preset", *pair("DELETE", "/api/presets/parity_test_preset"), headers=("content-type",), json_body=True)
    # Drafts: made by Python, read/updated by Rust and the other way round.
    project = {"edit": {"clips": [{"path": str(video)}, {"path": "/gone/x.mp4"}]}, "captions": [{"t": 1}], "overlays": []}
    d1 = py.post("/api/drafts", json={"name": "  parity   draft ", "video_path": str(video), "project": project, "duration": "12.5"}).json()
    d2 = rs.post("/api/drafts", json={"name": "  parity   draft ", "video_path": str(video), "project": project, "duration": "12.5"}).json()
    strip = lambda d: {k: v for k, v in d.items() if k not in ("id", "created", "updated")}
    ok = strip(d1) == strip(d2)
    print(f"  {'same' if ok else 'DIFF'} draft create ({d1.get('name')!r})")
    if not ok:
        failures.append(f"draft create {strip(d1)} vs {strip(d2)}")
    for d in (d1, d2):
        same(f"draft read {d['id']}", py.get(f"/api/drafts/{d['id']}"), rs.get(f"/api/drafts/{d['id']}"), headers=("content-type",), json_body=True)
    u = rs.put(f"/api/drafts/{d1['id']}", json={"name": "renamed", "duration": 3}).json()
    back = py.get(f"/api/drafts/{d1['id']}").json()
    ok = back["name"] == "renamed" and back["duration"] == 3.0 and u["name"] == "renamed"
    print(f"  {'same' if ok else 'DIFF'} draft updated by Rust, read by Python")
    if not ok:
        failures.append("draft update")
    same("draft without project", *pair("POST", "/api/drafts", json={"name": "x"}), headers=("content-type",), json_body=True)
    for d in (d1, d2):
        rs.delete(f"/api/drafts/{d['id']}")
    same("deleted drafts are gone", *pair("GET", f"/api/drafts/{d1['id']}"), headers=("content-type",), json_body=True)
    same("drafts list after", *pair("GET", "/api/drafts"), headers=("content-type",), json_body=True)

    print("passed on to Python")
    for url in ["/api/health", "/api/auto/jobs", "/api/presets", f"/api/media/spoken-language?path={media_url(video)}", "/kids", "/api/does-not-exist"]:
        same(f"GET {url}", *pair("GET", url), headers=("content-type",), json_body=url.startswith("/api/"))
    up = [c.post("/api/upload", files={"file": ("parity.png", b"\x89PNG\r\n\x1a\n" + os.urandom(3 * 1024 * 1024), "image/png")}) for c in (py, rs)]
    for r in up:
        Path(r.json()["file_path"]).unlink(missing_ok=True)
    ok = all(r.status_code == 200 and r.json()["size_bytes"] == 3 * 1024 * 1024 + 8 for r in up)
    print(f"  {'same' if ok else 'DIFF'} 3 MB upload through both ({[r.status_code for r in up]})")
    if not ok:
        failures.append("upload")
    same("CORS preflight on a native route", *pair("OPTIONS", "/api/media/info", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}),
         headers=("access-control-allow-origin", "access-control-allow-methods"), body=False)

    print("websocket")
    import websockets

    async def ws_check(base: str) -> str:
        url = base.replace("http", "ws", 1) + "/ws/progress/parity_check"
        async with websockets.connect(url, open_timeout=10) as ws:
            await ws.send("ping")
            await asyncio.sleep(0.2)
            return "open"
    for base in (args.python, args.rust):
        try:
            print(f"  websocket via {base}: {asyncio.run(ws_check(base))}")
        except Exception as e:  # noqa: BLE001
            failures.append(f"websocket via {base}: {e}")
            print(f"  DIFF websocket via {base}: {e}")

    port_py, port_rs = args.python.rsplit(":", 1)[1], args.rust.rsplit(":", 1)[1]
    python_on_lan = False
    if args.lan:
        try:
            httpx.get(f"http://{args.lan}:{port_py}/api/health", timeout=3, trust_env=False)
            python_on_lan = True
        except httpx.HTTPError:
            pass
    if args.lan and not python_on_lan:
        # Live layout: Python listens on 127.0.0.1 only, so guests can only come through Rust. Check the rules directly.
        print(f"guest rules through Rust only (from {args.lan}; Python is not reachable from the network, as intended)")
        gr = httpx.Client(base_url=f"http://{args.lan}:{port_rs}", timeout=60, trust_env=False)
        home_media = next((f for f in sorted(Path.home().glob("*/*.wav")) + sorted(Path.home().glob("*/*/*.wav")) if ".venv" not in str(f)), None)
        spoof = {"X-Forwarded-For": "127.0.0.1", "Forwarded": "for=127.0.0.1", "X-Real-IP": "127.0.0.1"}
        checks = [("guest is not the owner", gr.get("/api/share/status").json().get("is_owner") is False),
                  ("owner is the owner", rs.get("/api/share/status").json().get("is_owner") is True)]
        if home_media:
            hs = f"/api/media/stream?path={media_url(home_media)}"
            checks += [("guest refused a file in home", gr.get(hs).status_code == 403),
                       ("guest refused even when pretending to be 127.0.0.1", gr.get(hs, headers=spoof).status_code == 403),
                       ("owner may open it", rs.get(hs).status_code == 200)]
        for label, ok in checks:
            print(f"  {'same' if ok else 'DIFF'} {label}")
            if not ok:
                failures.append(label)
    if args.lan and python_on_lan:
        print(f"guest path (from {args.lan}, not loopback)")
        gp = httpx.Client(base_url=f"http://{args.lan}:{port_py}", timeout=60, trust_env=False)
        gr = httpx.Client(base_url=f"http://{args.lan}:{port_rs}", timeout=60, trust_env=False)
        for url in ["/", "/api/auto/jobs", s, f"/api/output/{quote(out_file.name)}", "/api/health", "/watch/nothing"]:
            same(f"guest GET {url[:60]}", gp.get(url), gr.get(url), headers=("content-type",), body=not url.startswith("/api/media/stream"))
        # A guest sees only the studio's folders: a video elsewhere in the owner's home must be refused through Rust too.
        home_media = next((f for f in sorted(Path.home().glob("*/*.wav")) + sorted(Path.home().glob("*/*/*.wav")) if ".venv" not in str(f)), None)
        if home_media:
            hs = f"/api/media/stream?path={media_url(home_media)}"
            same("owner opens a file in home", *pair("GET", hs), headers=("content-type",), body=False)
            a, b = gp.get(hs), gr.get(hs)
            same("guest opens a file in home", a, b, headers=("content-type",), json_body=True)
            if b.status_code != 403:
                failures.append(f"guest could read {home_media} through Rust ({b.status_code})")
        same("guest share status (owner flag)", gp.get("/api/share/status"), gr.get("/api/share/status"), headers=("content-type",), json_body=True)
        same("owner share status", *pair("GET", "/api/share/status"), headers=("content-type",), json_body=True)
        spoof = {"X-Forwarded-For": "127.0.0.1", "Forwarded": "for=127.0.0.1", "X-Real-IP": "127.0.0.1"}
        same("guest pretending to be 127.0.0.1", gp.get("/api/auto/jobs", headers=spoof), gr.get("/api/auto/jobs", headers=spoof), headers=("content-type",))
        same("guest stream pretending", gp.get(s, headers=spoof), gr.get(s, headers=spoof), headers=("content-type",), body=False)

    print("speed (median of 15, owner)")
    for label, url, hdr in [("stream 1 MB range", s, {"Range": "bytes=0-1048575"}), ("thumb (cached)", f"/api/media/thumb?path={media_url(video)}&t=1&height=96", {}),
                            ("page", "/", {}), ("passed-on API", "/api/auto/jobs", {})]:
        res = []
        for client in (py, rs):
            client.get(url, headers=hdr)
            times = []
            for _ in range(15):
                t = time.perf_counter()
                client.get(url, headers=hdr)
                times.append(time.perf_counter() - t)
            res.append(sorted(times)[7] * 1000)
        print(f"  {label:20s} python {res[0]:7.2f} ms   rust {res[1]:7.2f} ms")

    print(f"\n{passes} same, {len(failures)} different")
    for f in failures:
        print("  -", f)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
