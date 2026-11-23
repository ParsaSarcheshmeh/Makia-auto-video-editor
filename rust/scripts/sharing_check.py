#!/usr/bin/env python3
"""Checks the Rust port of home-network sharing (rust/crates/server/src/sharing.rs) against backend/sharing.py.

Runs a Rust server on a scratch folder (its own settings.json, uploads/ and output/), so the real PIN and share links are
never touched, and checks it from this computer (owner) and from the home-network address (guest):

    python3 rust/scripts/sharing_check.py --lan 192.168.1.20

Then the same settings.json is opened with Python's sharing.py: a PIN set by Rust must log in through Python with the
same cookie, a share link made by Rust must be found by Python, and one made by Python must work in Rust.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "rust" / "target" / "release" / "videostudio"
problems: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {label}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        problems.append(label)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lan", required=True)
    ap.add_argument("--port", type=int, default=18200)
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="vs-sharing-"))
    (tmp / "backend").mkdir()
    (tmp / "backend" / "worker.py").write_text("# marks this folder as a studio root for the test server\n")
    for d in ("uploads", "output", "cache", "fonts", "frontend/dist"):
        (tmp / d).mkdir(parents=True)
    (tmp / "frontend/dist/index.html").write_text("<p>test page</p>")
    video = tmp / "output" / "lesson نهایی.mp4"
    shutil.copy(next(ROOT.glob("output/*.mp4")), video)
    (tmp / "settings.json").write_text(json.dumps({"lan_enabled": True}))
    env = {**os.environ, "VIDEOSTUDIO_ROOT": str(tmp), "PORT": str(args.port)}
    server = subprocess.Popen([str(BIN), "--no-python"], env=env, stderr=subprocess.DEVNULL)
    try:
        own = httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=30, trust_env=False)
        guest = httpx.Client(base_url=f"http://{args.lan}:{args.port}", timeout=30, trust_env=False)
        for _ in range(50):
            try:
                own.get("/api/share/status")
                break
            except httpx.HTTPError:
                time.sleep(0.1)

        print("status and the first-use secret")
        st = own.get("/api/share/status").json()
        check("owner status", st["is_owner"] is True and st["lan_enabled"] is True and st["pin_set"] is False and st["port"] == args.port, str(st))
        check("guest status says guest", guest.get("/api/share/status").json()["is_owner"] is False)
        saved = json.loads((tmp / "settings.json").read_text())
        check("a secret was made and saved", len(saved.get("secret", "")) == 64 and "shares" in saved, str(saved))
        check("settings.json is private (0600)", oct((tmp / "settings.json").stat().st_mode & 0o777) == "0o600")

        print("owner-only changes")
        r = guest.post("/api/share/settings", json={"lan_enabled": False})
        check("a guest cannot change sharing", r.status_code == 403 and "owner" in r.json()["detail"], r.text)
        check("too short PIN refused", own.post("/api/share/settings", json={"pin": "12"}).status_code == 400)
        r = own.post("/api/share/settings", json={"pin": " 4321 "})
        check("owner sets a PIN", r.status_code == 200 and r.json()["pin_set"] is True, r.text)

        print("the gate with a PIN")
        check("guest page without login shows the login form", "family PIN" in guest.get("/").text)
        r = guest.get("/api/share/list")
        check("guest API without login: 401", r.status_code == 401 and r.json()["detail"] == "Family PIN required", r.text)
        check("owner never needs the PIN", own.get("/api/share/list").status_code == 200)
        check("health is public", guest.get("/api/health").status_code != 401)
        r = guest.post("/api/share/login", json={"pin": "0000"})
        check("wrong PIN: 401", r.status_code == 401 and r.json()["detail"] == "Wrong PIN", r.text)
        r = guest.post("/api/share/login", json={"pin": "4321"})
        cookie = r.cookies.get("vs_family", "")
        check("right PIN (spaces trimmed) sets the cookie", r.status_code == 200 and len(cookie) == 64, r.text)
        sc = r.headers.get("set-cookie", "")
        check("cookie is HttpOnly, SameSite=lax, 180 days", "HttpOnly" in sc and "SameSite=lax" in sc and "Max-Age=15552000" in sc, sc)
        logged = httpx.Client(base_url=f"http://{args.lan}:{args.port}", timeout=30, trust_env=False, cookies={"vs_family": cookie})
        check("guest with cookie gets in", logged.get("/api/share/list").status_code == 200)
        check("guest with a forged cookie does not", httpx.get(f"http://{args.lan}:{args.port}/api/share/list", cookies={"vs_family": "0" * 64}, trust_env=False).status_code == 401)
        codes = [guest.post("/api/share/login", json={"pin": "9999"}).status_code for _ in range(11)]
        check("after 10 wrong tries a minute: 429", codes[-1] == 429 and 401 in codes, str(codes))

        print("Python reads what Rust wrote")
        sys.path.insert(0, str(ROOT / "backend"))
        sharing = importlib.import_module("sharing")
        sharing.SETTINGS_PATH = tmp / "settings.json"
        sharing._login_attempts.clear()
        check("Python accepts the PIN Rust set, with the same cookie", sharing.check_login("4321", "x") == cookie)
        check("Python accepts Rust's cookie", sharing._cookie_ok(f"other=1; vs_family={cookie}"))

        print("share links")
        r = logged.post("/api/share/create", json={"path": str(video), "title": "درس"})
        item = r.json()
        check("guest may share an export", r.status_code == 200 and len(item.get("token", "")) == 12 and item["title"] == "درس", r.text)
        again = own.post("/api/share/create", json={"path": str(video)}).json()
        check("sharing the same file again gives the same link", again["token"] == item["token"])
        outside = tmp / "cache" / "x.mp4"
        shutil.copy(video, outside)
        r = own.post("/api/share/create", json={"path": str(outside)})
        check("only exports and uploads can be shared", r.status_code == 400, r.text)
        token = item["token"]
        check("Python finds Rust's link", sharing.get_share(token) is not None)
        f = guest.get(f"/api/share/file/{token}", headers={"Range": "bytes=0-99"})
        check("link plays without the PIN (range)", f.status_code == 206 and len(f.content) == 100 and f.headers["content-type"] == "video/mp4", f"{f.status_code} {f.headers}")
        d = guest.head(f"/api/share/file/{token}?download=1")
        check("download names the file (non-ASCII safe)", "filename*=utf-8''lesson%20%D9%86%D9%87%D8%A7%DB%8C%DB%8C.mp4" in d.headers.get("content-disposition", ""), d.headers.get("content-disposition", ""))
        w = guest.get(f"/watch/{token}")
        expect = sharing.watch_page(token, sharing.get_share(token))
        check("watch page is byte-identical to Python's", w.status_code == 200 and w.text == expect)
        check("unknown link: 404 page", guest.get("/watch/nope").status_code == 404 and guest.get("/api/share/file/nope").status_code == 404)
        listed = own.get("/api/share/list").json()
        py_listed = sharing.list_shares()
        check("list matches Python's", [(x["token"], x["exists"], x["title"]) for x in listed] == [(x["token"], x["exists"], x["title"]) for x in py_listed])
        py_item = sharing.create_share(tmp / "uploads" / "missing.mp4", "gone")
        listed = own.get("/api/share/list").json()
        check("a link Python made shows in Rust's list (missing file marked)", any(x["token"] == py_item["token"] and x["exists"] is False for x in listed))
        check("guest cannot delete links", logged.delete(f"/api/share/{token}").status_code == 403)
        check("owner deletes a link", own.delete(f"/api/share/{token}").json() == {"status": "deleted"} and sharing.get_share(token) is None)
        check("deleting twice: 404", own.delete(f"/api/share/{token}").status_code == 404)

        print("guest file view")
        home_media = next((p for p in sorted(Path.home().glob("*/*.wav")) + sorted(Path.home().glob("*/*/*.wav")) if ".venv" not in str(p)), None)
        if home_media:
            from urllib.parse import quote
            q = f"/api/media/stream?path={quote(str(home_media), safe='')}"
            check("owner may stream from home", own.get(q).status_code == 200)
            check("guest may not stream from home", logged.get(q).status_code == 403)
            check("guest may stream an export", logged.get(f"/api/media/stream?path={quote(str(video), safe='')}", headers={"Range": "bytes=0-9"}).status_code == 206)

        print("switching sharing off")
        own.post("/api/share/settings", json={"lan_enabled": False, "clear_pin": True})
        r = logged.get("/api/share/list")
        check("guests are refused once sharing is off", r.status_code == 403 and r.json()["detail"] == "Home network sharing is off", r.text)
        check("blocked page for the browser", "sharing is off" in guest.get("/").text)
        check("the owner is never blocked", own.get("/api/share/list").status_code == 200)
    finally:
        server.send_signal(signal.SIGINT)
        server.wait(timeout=10)
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'all sharing checks passed' if not problems else f'{len(problems)} failed: ' + ', '.join(problems)}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
