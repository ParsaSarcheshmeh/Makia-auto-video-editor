#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
music_library.py — Free-to-use music and sound effects from the web.

Sources (no API key needed):

* Openverse (api.openverse.org) — indexes Creative Commons audio from
  Jamendo (music), Freesound (sound effects) and Wikimedia Commons.
* ccMixter (ccmixter.org/api/query) — CC-licensed instrumentals and remixes.

"No copyright" in practice means a licence that allows reuse, so every result
keeps its licence and a ready-made attribution line. Two usage modes:

* "any"      — CC0, public domain, CC BY, CC BY-SA: fine even for monetised
               posts (BY/BY-SA still need the credit line).
* "personal" — the above plus CC BY-NC and BY-NC-SA: fine for family and
               personal videos that make no money. Far more music qualifies.

No-derivatives (ND) tracks are never returned: putting music under a video
counts as adapting it.

Downloading is the only place this module touches the network with a URL that
came from outside, so `download()` accepts only https URLs on the hosts these
sources serve audio from, caps the size, and checks the content type.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode, urlparse

import httpx

OPENVERSE = "https://api.openverse.org/v1/audio/"
CCMIXTER = "https://ccmixter.org/api/query"
USER_AGENT = "VideoStudioAI/1.0 (local family video editor)"
MAX_DOWNLOAD = 60 * 1024 * 1024
LICENSES = {
    "any": ["cc0", "pdm", "by", "by-sa"],
    "personal": ["cc0", "pdm", "by", "by-sa", "by-nc", "by-nc-sa"],
}

# Hosts the audio files are served from. Anything else is refused.
ALLOWED_HOST_SUFFIXES = (
    "jamendo.com", "freesound.org", "wikimedia.org", "ccmixter.org", "openverse.org",
)

MOODS: List[Dict[str, str]] = [
    {"id": "happy", "label": "Happy", "q": "happy upbeat"},
    {"id": "chill", "label": "Chill / Lo-fi", "q": "lofi chill"},
    {"id": "cinematic", "label": "Cinematic", "q": "cinematic epic"},
    {"id": "emotional", "label": "Emotional piano", "q": "piano emotional"},
    {"id": "acoustic", "label": "Acoustic", "q": "acoustic guitar"},
    {"id": "electronic", "label": "Electronic", "q": "electronic dance"},
    {"id": "hiphop", "label": "Hip-hop beat", "q": "hip hop beat instrumental"},
    {"id": "ambient", "label": "Ambient", "q": "ambient calm"},
    {"id": "corporate", "label": "Vlog / Corporate", "q": "corporate motivational"},
    {"id": "kids", "label": "Kids / Fun", "q": "funny kids"},
    {"id": "romantic", "label": "Romantic", "q": "romantic love"},
    {"id": "travel", "label": "Travel", "q": "travel summer"},
    {"id": "sport", "label": "Sport / Energy", "q": "energetic rock"},
    {"id": "oriental", "label": "Oriental / Persian", "q": "oriental persian"},
    {"id": "jazz", "label": "Jazz", "q": "jazz"},
    {"id": "classical", "label": "Classical", "q": "classical"},
    {"id": "suspense", "label": "Suspense", "q": "suspense dark"},
    {"id": "birthday", "label": "Celebration", "q": "celebration party"},
]

SFX: List[Dict[str, str]] = [
    {"id": "whoosh", "label": "Whoosh", "q": "whoosh"},
    {"id": "pop", "label": "Pop", "q": "pop"},
    {"id": "click", "label": "Click", "q": "click"},
    {"id": "ding", "label": "Ding", "q": "ding bell"},
    {"id": "applause", "label": "Applause", "q": "applause"},
    {"id": "laugh", "label": "Laugh", "q": "laugh"},
    {"id": "boom", "label": "Boom", "q": "boom explosion"},
    {"id": "camera", "label": "Camera shutter", "q": "camera shutter"},
    {"id": "typing", "label": "Typing", "q": "keyboard typing"},
    {"id": "notification", "label": "Notification", "q": "notification"},
    {"id": "cash", "label": "Cash register", "q": "cash register"},
    {"id": "drumroll", "label": "Drum roll", "q": "drum roll"},
    {"id": "swoosh", "label": "Swoosh", "q": "swoosh transition"},
    {"id": "glitch", "label": "Glitch", "q": "glitch"},
    {"id": "crowd", "label": "Crowd", "q": "crowd cheer"},
    {"id": "nature", "label": "Birds / Nature", "q": "birds nature"},
    {"id": "rain", "label": "Rain", "q": "rain"},
    {"id": "heartbeat", "label": "Heartbeat", "q": "heartbeat"},
]

_CACHE: Dict[str, Any] = {}
_CLIENT: Optional[httpx.Client] = None
_CACHE_TTL = 30 * 60


def _cached(key: str) -> Optional[Any]:
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _CACHE_TTL:
        return hit[1]
    return None


def _get(url: str, **kwargs: Any) -> httpx.Response:
    """GET with a few retries. Openverse sits behind Cloudflare, which now and
    then answers a challenge page (403) or drops the TLS connection, most of
    all through a local proxy; a second or third try usually goes through."""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=20, follow_redirects=True)
    last: Optional[Exception] = None
    for attempt in range(4):
        try:
            resp = _CLIENT.get(url, **kwargs)
            if resp.status_code in (403, 429, 502, 503, 504) and attempt < 3:
                time.sleep(0.8 * (attempt + 1))
                continue
            return resp
        except httpx.TransportError as exc:
            last = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"network error: {last}")


def _host_allowed(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and any(host == s or host.endswith("." + s) for s in ALLOWED_HOST_SUFFIXES)


def _license_label(code: str, version: str = "") -> str:
    code = (code or "").lower()
    if code in ("cc0", "pdm"):
        return "Public domain (CC0)" if code == "cc0" else "Public domain"
    return f"CC {code.upper()} {version}".strip()


def _openverse(query: str, kind: str, page: int, usage: str) -> List[Dict[str, Any]]:
    params: Dict[str, Any] = {"q": query, "page": page, "page_size": 20, "mature": "false"}
    if kind == "sfx":
        params["source"] = "freesound"
        params["length"] = "short"
    else:
        params["source"] = "jamendo,wikimedia_audio"
    params["license"] = ",".join(LICENSES.get(usage, LICENSES["personal"]))
    url = f"{OPENVERSE}?{urlencode(params)}"
    resp = _get(url)
    if resp.status_code == 429:
        raise RuntimeError("too many searches in a short time — wait a minute and try again")
    resp.raise_for_status()
    items: List[Dict[str, Any]] = []
    for r in resp.json().get("results", []):
        file_url = str(r.get("url") or "")
        if not _host_allowed(file_url):
            continue
        dur = (r.get("duration") or 0) / 1000.0
        if kind == "music" and dur and (dur < 20 or dur > 20 * 60):
            continue
        lic = str(r.get("license") or "")
        items.append({
            "id": f"ov_{r.get('id')}",
            "title": str(r.get("title") or "Untitled")[:120],
            "creator": str(r.get("creator") or "Unknown")[:80],
            "duration": round(dur, 1),
            "url": file_url,
            "page_url": r.get("foreign_landing_url") or "",
            "license": lic,
            "license_label": _license_label(lic, str(r.get("license_version") or "")),
            "license_url": r.get("license_url") or "",
            "attribution": r.get("attribution") or "",
            "needs_credit": lic not in ("cc0", "pdm"),
            "commercial_ok": "nc" not in lic,
            "source": r.get("source") or "openverse",
            "genres": (r.get("genres") or [])[:3],
            "thumbnail": r.get("thumbnail") or "",
        })
    return items


def _ccmixter(query: str, page: int, usage: str) -> List[Dict[str, Any]]:
    params = {"f": "json", "limit": 15, "offset": (page - 1) * 15, "sort": "rank",
              "tags": "instrumental", "search": query, "search_type": "any"}
    resp = _get(f"{CCMIXTER}?{urlencode(params)}")
    resp.raise_for_status()
    items: List[Dict[str, Any]] = []
    for r in resp.json():
        files = [f for f in r.get("files", []) if str(f.get("download_url", "")).lower().endswith(".mp3")]
        if not files:
            continue
        file_url = str(files[0]["download_url"]).replace("http://", "https://", 1)
        if not _host_allowed(file_url):
            continue
        lic_url = str(r.get("license_url") or "")
        m_code = re.search(r"/licenses/([a-z-]+)/", lic_url)
        code = "cc0" if "zero" in lic_url else (m_code.group(1) if m_code else "by")
        if "nd" in code.split("-") or code not in LICENSES.get(usage, LICENSES["personal"]):
            continue
        title, creator = str(r.get("upload_name") or "Untitled"), str(r.get("user_name") or "Unknown")
        dur = 0.0
        fmt = files[0].get("file_format_info") or {}
        ps = str(fmt.get("ps") or "")
        m = re.match(r"(?:(\d+):)?(\d+):(\d+)", ps)
        if m:
            dur = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        items.append({
            "id": f"cc_{r.get('upload_id')}",
            "title": title[:120], "creator": creator[:80], "duration": float(dur),
            "url": file_url, "page_url": r.get("file_page_url") or "",
            "license": code, "license_label": str(r.get("license_name") or _license_label(code)),
            "license_url": lic_url,
            "attribution": f'"{title}" by {creator} (ccmixter.org) is licensed under {r.get("license_name") or "CC BY"}.',
            "needs_credit": code != "cc0", "commercial_ok": "nc" not in code,
            "source": "ccmixter", "genres": [], "thumbnail": "",
        })
    return items


def search(query: str = "", kind: str = "music", mood: str = "", page: int = 1,
           usage: str = "personal") -> Dict[str, Any]:
    kind = "sfx" if kind == "sfx" else "music"
    table = SFX if kind == "sfx" else MOODS
    q = (query or "").strip()[:100]
    if not q and mood:
        q = next((m["q"] for m in table if m["id"] == mood), mood)
    if not q:
        q = "happy upbeat" if kind == "music" else "whoosh"
    page = max(1, min(20, int(page or 1)))
    usage = usage if usage in LICENSES else "personal"
    key = json.dumps([q, kind, page, usage])
    hit = _cached(key)
    if hit is not None:
        return hit
    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    try:
        results += _openverse(q, kind, page, usage)
    except Exception as exc:  # network trouble → still try the other source
        errors.append(f"Openverse: {exc}")
    if kind == "music":
        try:
            results += _ccmixter(q, page, usage)
        except Exception as exc:
            errors.append(f"ccMixter: {exc}")
    payload = {"query": q, "kind": kind, "page": page, "results": results, "errors": errors}
    if results:
        _CACHE[key] = (time.time(), payload)
    return payload


def download(url: str, dest_dir: Path, title: str = "") -> Path:
    """Fetch an audio file from an allowed host into dest_dir (cached by URL).

    ccMixter refuses hot-linked downloads, so a Referer on its own site is sent.
    """
    if not _host_allowed(url):
        raise ValueError("That audio host is not on the allowed list.")
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title or "track").strip("_")[:40] or "track"
    for existing in dest_dir.glob(f"music_{digest}_*"):
        if existing.is_file() and existing.stat().st_size > 1024:
            return existing
    tmp = dest_dir / f".dl_{digest}.part"
    ext = ".mp3"
    size = 0
    try:
        headers = {"User-Agent": USER_AGENT}
        if "ccmixter.org" in (urlparse(url).hostname or ""):
            headers["Referer"] = "https://ccmixter.org/"
        with httpx.stream("GET", url, headers=headers, timeout=60,
                          follow_redirects=True) as resp:
            resp.raise_for_status()
            # Redirects must also land on an allowed host.
            if not _host_allowed(str(resp.url)):
                raise ValueError("The download redirected to a host that is not allowed.")
            ctype = resp.headers.get("content-type", "").lower()
            if not (ctype.startswith("audio/") or "octet-stream" in ctype or "ogg" in ctype):
                raise ValueError(f"Not an audio file (content-type {ctype or 'unknown'}).")
            if "ogg" in ctype:
                ext = ".ogg"
            elif "wav" in ctype:
                ext = ".wav"
            elif "flac" in ctype:
                ext = ".flac"
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_bytes(1 << 16):
                    size += len(chunk)
                    if size > MAX_DOWNLOAD:
                        raise ValueError("The audio file is larger than 60 MB.")
                    fh.write(chunk)
        if size < 1024:
            raise ValueError("The download was empty.")
        final = dest_dir / f"music_{digest}_{slug}{ext}"
        tmp.replace(final)
        return final
    finally:
        tmp.unlink(missing_ok=True)


def catalog() -> Dict[str, Any]:
    return {"moods": MOODS, "sfx": SFX, "licenses": LICENSES}
