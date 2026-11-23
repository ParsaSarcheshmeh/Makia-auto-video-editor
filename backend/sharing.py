#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sharing.py — Let the family use the studio over the home Wi-Fi.

How it works:

* The server listens on every interface (0.0.0.0), but `LanGate` — an ASGI
  middleware in front of the whole app — decides per request:
    - requests from this laptop (loopback) are the **owner** and always pass;
    - anyone else is a **guest** and passes only while "home network sharing"
      is switched on, and, if a family PIN is set, only after logging in.
* Guests get a smaller file view: they can open media inside the studio's
  uploads/output/cache folders but never the owner's home folder
  (`is_guest()` is read by the path checks in api.py).
* Share links (`/watch/<token>`) are pages for one exported video. The token
  itself is the permission, so a family member can open a link from Telegram
  without the PIN — as long as sharing is on and they are on the same network.

State (on/off, PIN hash, share tokens) lives in `settings.json` next to the
project so it survives restarts. The PIN is stored as a salted PBKDF2 hash;
the login cookie is an HMAC of that hash, so changing the PIN logs everyone out.
"""
from __future__ import annotations

import contextvars
import hashlib
import hmac
import html
import ipaddress
import json
import os
import secrets
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "settings.json"
COOKIE = "vs_family"

_guest: contextvars.ContextVar[bool] = contextvars.ContextVar("vs_guest", default=False)
_lock = threading.Lock()
_login_attempts: Dict[str, List[float]] = {}


def is_guest() -> bool:
    """True while handling a request that came from another device."""
    return _guest.get()


# ─────────────────────────────────────────────────────────────
# Settings file
# ─────────────────────────────────────────────────────────────
def _load() -> Dict[str, Any]:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {}


def _save(data: Dict[str, Any]) -> None:
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(SETTINGS_PATH)


def _settings() -> Dict[str, Any]:
    with _lock:
        data = _load()
        if not data.get("secret"):
            data["secret"] = secrets.token_hex(32)
            data.setdefault("lan_enabled", False)
            data.setdefault("shares", {})
            _save(data)
        return data


def _update(**changes: Any) -> Dict[str, Any]:
    with _lock:
        data = _load()
        data.update(changes)
        _save(data)
        return data


def lan_enabled() -> bool:
    return bool(_settings().get("lan_enabled"))


def set_lan(enabled: bool) -> None:
    _settings()
    _update(lan_enabled=bool(enabled))


def _hash_pin(pin: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), bytes.fromhex(salt), 200_000).hex()


def set_pin(pin: Optional[str]) -> None:
    """Set (4–12 digits/letters) or clear (None/"") the family PIN."""
    _settings()
    if not pin:
        _update(pin_hash=None, pin_salt=None)
        return
    pin = pin.strip()
    if not (4 <= len(pin) <= 32):
        raise ValueError("The PIN must be 4 to 32 characters.")
    salt = secrets.token_hex(16)
    _update(pin_hash=_hash_pin(pin, salt), pin_salt=salt)


def pin_set() -> bool:
    return bool(_settings().get("pin_hash"))


def _cookie_value(data: Dict[str, Any]) -> str:
    return hmac.new(bytes.fromhex(data["secret"]), str(data.get("pin_hash")).encode(), "sha256").hexdigest()


def check_login(pin: str, client_ip: str) -> Optional[str]:
    """Return the cookie value on a correct PIN, None otherwise (10 tries/min/IP)."""
    now = time.time()
    tries = [t for t in _login_attempts.get(client_ip, []) if now - t < 60]
    if len(tries) >= 10:
        raise PermissionError("Too many wrong PINs — wait a minute.")
    data = _settings()
    if not data.get("pin_hash"):
        return _cookie_value(data)
    if hmac.compare_digest(_hash_pin(pin.strip(), data["pin_salt"]), data["pin_hash"]):
        _login_attempts.pop(client_ip, None)
        return _cookie_value(data)
    tries.append(now)
    _login_attempts[client_ip] = tries
    return None


def _cookie_ok(cookie_header: str) -> bool:
    data = _settings()
    if not data.get("pin_hash"):
        return True
    wanted = _cookie_value(data)
    for part in cookie_header.split(";"):
        name, _, value = part.strip().partition("=")
        if name == COOKIE and hmac.compare_digest(value, wanted):
            return True
    return False


# ─────────────────────────────────────────────────────────────
# Network addresses
# ─────────────────────────────────────────────────────────────
def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return host in ("localhost", "testclient")


def lan_addresses() -> List[str]:
    """Private IPv4 addresses of real network cards (no Docker/VPN bridges)."""
    found: List[str] = []
    try:
        out = subprocess.run(["ip", "-j", "-4", "addr"], capture_output=True, text=True, timeout=3).stdout
        for iface in json.loads(out or "[]"):
            name = str(iface.get("ifname") or "")
            if name == "lo" or name.startswith(("docker", "br-", "veth", "virbr", "tun", "wg", "zeronet", "tailscale")):
                continue
            for addr in iface.get("addr_info", []):
                ip = addr.get("local")
                if ip and ipaddress.ip_address(ip).is_private:
                    found.append(ip)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if not found:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("192.168.0.1", 9))
                found.append(s.getsockname()[0])
        except OSError:
            pass
    return found


def public_host() -> str:
    """The address people connect to. Behind the Rust front door (rust/) this Python listens on 127.0.0.1 only and the
    front door says where it listens itself in VIDEOSTUDIO_PUBLIC_HOST; run alone, it is this server's own HOST."""
    return os.environ.get("VIDEOSTUDIO_PUBLIC_HOST") or os.environ.get("HOST", "0.0.0.0")


def public_port() -> int:
    """The port people connect to (8000 by default), not the loopback port Python may be on behind the front door."""
    return int(os.environ.get("VIDEOSTUDIO_PUBLIC_PORT") or os.environ.get("PORT") or 8000)


def status(port: int, owner: bool) -> Dict[str, Any]:
    host = socket.gethostname()
    urls = [f"http://{ip}:{port}" for ip in lan_addresses()]
    return {
        "lan_enabled": lan_enabled(),
        "pin_set": pin_set(),
        "is_owner": owner,
        "urls": urls,
        "mdns_url": f"http://{host}.local:{port}",
        "port": port,
        "bound_all": public_host() in ("0.0.0.0", "::"),
        "firewall_hint": f"sudo ufw allow {port}/tcp",
    }


# ─────────────────────────────────────────────────────────────
# Share links
# ─────────────────────────────────────────────────────────────
def create_share(path: Path, title: str = "") -> Dict[str, Any]:
    data = _settings()
    shares = data.get("shares") or {}
    for token, item in shares.items():
        if item.get("path") == str(path):
            return {"token": token, **item}
    token = secrets.token_urlsafe(9)
    item = {"path": str(path), "name": path.name, "title": (title or path.stem)[:120], "created": time.time()}
    shares[token] = item
    _update(shares=shares)
    return {"token": token, **item}


def list_shares() -> List[Dict[str, Any]]:
    shares = _settings().get("shares") or {}
    return [
        {"token": t, **v, "exists": Path(v.get("path", "")).is_file()}
        for t, v in sorted(shares.items(), key=lambda kv: -float(kv[1].get("created", 0)))
    ]


def get_share(token: str) -> Optional[Dict[str, Any]]:
    item = (_settings().get("shares") or {}).get(token)
    if not item or not Path(item.get("path", "")).is_file():
        return None
    return item


def delete_share(token: str) -> bool:
    data = _settings()
    shares = data.get("shares") or {}
    if token not in shares:
        return False
    shares.pop(token)
    _update(shares=shares)
    return True


def watch_page(token: str, item: Dict[str, Any]) -> str:
    """Self-contained watch page for one shared video (works on any phone)."""
    title = html.escape(item.get("title") or item.get("name") or "Video")
    src = f"/api/share/file/{quote(token)}"
    name = html.escape(item.get("name") or "video.mp4")
    suffix = Path(item.get("path", "")).suffix.lower()
    if suffix in (".mp3", ".wav"):
        player = f'<audio controls autoplay src="{src}"></audio>'
    elif suffix == ".gif":
        player = f'<img src="{src}" alt="{title}">'
    else:
        player = f'<video controls playsinline autoplay src="{src}"></video>'
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<meta property="og:title" content="{title}">
<style>
:root{{color-scheme:dark}}
body{{margin:0;min-height:100vh;background:#0c0d12;color:#f1f5f9;font-family:system-ui,'Vazirmatn',sans-serif;
display:flex;flex-direction:column;align-items:center;justify-content:center;gap:16px;padding:16px;box-sizing:border-box}}
video,img{{max-width:min(960px,100%);max-height:78vh;border-radius:14px;background:#000;box-shadow:0 20px 60px #0008}}
audio{{width:min(520px,100%)}}
h1{{font-size:17px;margin:0;text-align:center;font-weight:600}}
a{{background:#6366f1;color:#fff;text-decoration:none;padding:11px 20px;border-radius:12px;font-weight:700;font-size:14px}}
p{{color:#94a3b8;font-size:12px;margin:0}}
</style></head><body>
<h1 dir="auto">{title}</h1>
{player}
<a href="{src}?download=1" download="{name}">Download</a>
<p>Shared from MakiaAutoVideo on the home network</p>
</body></html>"""


LOGIN_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MakiaAutoVideo · Family login</title>
<style>
:root{color-scheme:dark}
body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0c0d12;color:#f1f5f9;
font-family:system-ui,sans-serif;padding:16px;box-sizing:border-box}
form{background:#141620;border:1px solid #262a3b;border-radius:18px;padding:28px;width:min(340px,100%);
display:flex;flex-direction:column;gap:14px;box-sizing:border-box}
h1{font-size:18px;margin:0}
p{margin:0;color:#94a3b8;font-size:13px}
input{font-size:22px;letter-spacing:6px;text-align:center;padding:12px;border-radius:12px;border:1px solid #334155;
background:#0c0d12;color:#fff}
button{padding:12px;border:0;border-radius:12px;background:#6366f1;color:#fff;font-weight:700;font-size:15px}
.err{color:#fb7185;min-height:1em}
</style></head><body>
<form id="f"><h1>MakiaAutoVideo</h1><p>Enter the family PIN to open the editor.</p>
<input id="pin" type="password" inputmode="numeric" autocomplete="current-password" autofocus required>
<button>Open</button><p class="err" id="e"></p></form>
<script>
document.getElementById('f').onsubmit=async(ev)=>{ev.preventDefault();
const r=await fetch('/api/share/login',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({pin:document.getElementById('pin').value})});
if(r.ok){location.href='/'}else{const d=await r.json().catch(()=>({}));
document.getElementById('e').textContent=d.detail||'Wrong PIN'}};
</script></body></html>"""

BLOCKED_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Sharing is off</title>
<style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0c0d12;color:#cbd5e1;
font-family:system-ui,sans-serif;text-align:center;padding:24px}</style></head>
<body><div><h2>Home network sharing is off</h2>
<p>Ask the owner to turn on "Share on home Wi-Fi" in MakiaAutoVideo's Share tab.</p></div></body></html>"""


# ─────────────────────────────────────────────────────────────
# ASGI gate
# ─────────────────────────────────────────────────────────────
# Paths a guest may open without the PIN cookie.
_PUBLIC_PREFIXES = ("/watch/", "/api/share/file/", "/api/share/login", "/api/health", "/health", "/login")


def _ai_gateway_on() -> bool:
    """Is "serve my local models to my other devices" switched on?"""
    try:
        from ai import store
        return bool(store.get_prefs().get("serve_enabled"))
    except Exception:
        return False


class LanGate:
    """Owner (loopback) passes; guests need sharing on (+ PIN cookie if set)."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        client = (scope.get("client") or ("127.0.0.1", 0))[0]
        if _is_loopback(str(client)):
            token = _guest.set(False)
            try:
                await self.app(scope, receive, send)
            finally:
                _guest.reset(token)
            return

        path = scope.get("path", "")
        if path.startswith("/ai/v1/") and _ai_gateway_on():
            # The device gateway checks its own bearer key, so it does not need
            # the family PIN or the studio's sharing switch.
            token = _guest.set(True)
            try:
                await self.app(scope, receive, send)
            finally:
                _guest.reset(token)
            return
        if not lan_enabled():
            await _deny(scope, receive, send, 403, BLOCKED_PAGE, "Home network sharing is off")
            return
        public = any(path.startswith(p) for p in _PUBLIC_PREFIXES)
        if not public:
            cookie = ""
            for key, value in scope.get("headers", []):
                if key == b"cookie":
                    cookie = value.decode("latin-1")
            if not _cookie_ok(cookie):
                if scope["type"] == "http" and not path.startswith(("/api/", "/ws/")):
                    await _deny(scope, receive, send, 200, LOGIN_PAGE, "")
                else:
                    await _deny(scope, receive, send, 401, "", "Family PIN required")
                return
        token = _guest.set(True)
        try:
            await self.app(scope, receive, send)
        finally:
            _guest.reset(token)


async def _deny(scope: Dict[str, Any], receive: Any, send: Any, status_code: int, page: str, message: str) -> None:
    if scope["type"] == "websocket":
        await send({"type": "websocket.close", "code": 4403})
        return
    wants_json = scope.get("path", "").startswith("/api/")
    if wants_json or not page:
        body = json.dumps({"detail": message}).encode()
        ctype = b"application/json"
    else:
        body = page.encode("utf-8")
        ctype = b"text/html; charset=utf-8"
    await send({"type": "http.response.start", "status": status_code,
                "headers": [(b"content-type", ctype), (b"content-length", str(len(body)).encode()),
                            (b"cache-control", b"no-store")]})
    await send({"type": "http.response.body", "body": body})
