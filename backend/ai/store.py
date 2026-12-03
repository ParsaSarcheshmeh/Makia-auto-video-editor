"""Saved AI settings: custom providers and the per-task routing.

A *provider* is any HTTP server that speaks one of the supported protocols:

    openai    OpenAI-style API (llama.cpp server, Ollama /v1, LM Studio, vLLM,
              LocalAI, OpenRouter, Groq, OpenAI ...). Serves chat, vision,
              transcription and image tasks.
    acestep   an ACE-Step `ace-server` (text to music).
    a1111     Stable Diffusion WebUI / Forge (`/sdapi/v1/txt2img`).

There is no limit on how many providers you save, and each *task* (verify,
translate, music ...) points at one of them, or at a local model, on its own.

The file holds API keys, so it is written atomically with mode 0600 and the
public view never contains a key — only `has_key` and the last four characters.

A route is `{"source": "auto" | "local" | "provider", "provider_id", "model",
"local_model", "fallback"}`. `auto` means "local model if one is installed,
otherwise nothing"; `fallback` is a provider id used only when the first choice
fails (empty = never leave the chosen source).
"""
from __future__ import annotations

import copy
import json
import os
import re
import secrets
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = ROOT / "ai_settings.json"

PROTOCOLS = ("openai", "acestep", "a1111")

# Which tasks each protocol can serve. The UI uses this to offer only
# compatible providers for a task, and the router refuses anything else.
PROTOCOL_TASKS: Dict[str, tuple] = {
    "openai": ("transcribe", "verify", "emphasis", "translate", "vision", "ideas", "effects", "image", "autoedit", "plan",
               "agent", "thumbtext"),
    "acestep": ("music",),
    "a1111": ("image",),
}

# The tasks (levels) the studio can route. Order is the order shown in the UI.
TASKS = (
    "transcribe", "verify", "emphasis", "translate",
    "music", "vision", "ideas", "effects", "image", "autoedit", "plan", "watch",
    "agent", "thumbtext",
)

_lock = threading.RLock()
_NAME_MAX = 60
_HEADER_MAX = 12


class ProviderError(ValueError):
    """Bad provider input; the message is safe to show to the user."""


def _default_route() -> Dict[str, str]:
    return {"source": "auto", "provider_id": "", "model": "", "local_model": "", "fallback": ""}


def _empty() -> Dict[str, Any]:
    return {
        "version": 1,
        "providers": [],
        "routes": {t: _default_route() for t in TASKS},
        "prefs": {"keep_alive_min": 5, "serve_enabled": False, "serve_key": ""},
    }


def _load() -> Dict[str, Any]:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _empty()
    except Exception:
        return _empty()
    base = _empty()
    providers = data.get("providers")
    if isinstance(providers, list):
        base["providers"] = [p for p in providers if isinstance(p, dict) and p.get("id")]
    routes = data.get("routes")
    if isinstance(routes, dict):
        for task in TASKS:
            route = routes.get(task)
            if isinstance(route, dict):
                base["routes"][task].update({k: str(route.get(k, "") or "") for k in base["routes"][task]})
    prefs = data.get("prefs")
    if isinstance(prefs, dict):
        base["prefs"].update(prefs)
    return base


def _save(data: Dict[str, Any]) -> None:
    """Write via a temp file + rename so a crash never leaves half a file."""
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, SETTINGS_PATH)
    os.chmod(SETTINGS_PATH, 0o600)


# ─────────────────────────────────────────────────────────────
# Provider validation
# ─────────────────────────────────────────────────────────────
def normalize_url(raw: str, protocol: str) -> str:
    """Return a clean base URL, or raise ProviderError.

    Only http and https are accepted (a phone on the LAN is plain http, a
    hosted service is https). For the OpenAI-style protocol a bare host such
    as `http://192.168.1.50:8080` gets `/v1` appended, because every server
    of that family serves its API under `/v1`.
    """
    text = (raw or "").strip()
    if not text:
        raise ProviderError("Enter the provider's address, e.g. http://192.168.1.50:8080")
    if "://" not in text:
        text = "http://" + text
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https"):
        raise ProviderError("The address must start with http:// or https://")
    if not parsed.hostname or not re.fullmatch(r"[A-Za-z0-9._\-]+|[0-9A-Fa-f:.]+", parsed.hostname):
        raise ProviderError("The address has no valid host name")
    try:
        parsed.port  # raises ValueError for a non-numeric or out-of-range port
    except ValueError:
        raise ProviderError("The port in the address is not valid")
    if parsed.username or parsed.password:
        raise ProviderError("Put the key in the API key field, not inside the address")
    path = parsed.path.rstrip("/")
    if protocol == "openai" and path == "":
        path = "/v1"
    netloc = parsed.netloc
    return f"{parsed.scheme}://{netloc}{path}"


def _clean_headers(raw: Any) -> Dict[str, str]:
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise ProviderError("Extra headers must be name/value pairs")
    out: Dict[str, str] = {}
    for key, value in list(raw.items())[:_HEADER_MAX]:
        name, val = str(key).strip(), str(value).strip()
        if not name:
            continue
        if not re.fullmatch(r"[A-Za-z0-9\-_]{1,64}", name):
            raise ProviderError(f"'{name}' is not a valid header name")
        if "\r" in val or "\n" in val or len(val) > 2000:
            raise ProviderError(f"The value of header '{name}' is not valid")
        out[name] = val
    return out


def _validate(data: Dict[str, Any], existing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    prev = existing or {}
    protocol = str(data.get("protocol", prev.get("protocol", "openai"))).strip()
    if protocol not in PROTOCOLS:
        raise ProviderError(f"Unknown protocol '{protocol}'")
    name = str(data.get("name", prev.get("name", ""))).strip()
    if not name or len(name) > _NAME_MAX:
        raise ProviderError(f"Give the provider a name (up to {_NAME_MAX} characters)")
    base_url = normalize_url(str(data.get("base_url", prev.get("base_url", ""))), protocol)
    try:
        timeout = float(data.get("timeout", prev.get("timeout", 120)))
    except (TypeError, ValueError):
        raise ProviderError("Timeout must be a number of seconds")
    api_key = prev.get("api_key", "")
    if data.get("api_key") is not None:
        api_key = str(data["api_key"]).strip()
        if "\r" in api_key or "\n" in api_key:
            raise ProviderError("The API key contains a line break")
    return {
        "id": prev.get("id") or "p_" + secrets.token_hex(4),
        "name": name,
        "protocol": protocol,
        "base_url": base_url,
        "api_key": api_key,
        "headers": _clean_headers(data["headers"]) if "headers" in data else prev.get("headers", {}),
        "verify_tls": bool(data.get("verify_tls", prev.get("verify_tls", True))),
        "timeout": min(1800.0, max(5.0, timeout)),
        "enabled": bool(data.get("enabled", prev.get("enabled", True))),
        "notes": str(data.get("notes", prev.get("notes", "")))[:300],
    }


def public_provider(p: Dict[str, Any]) -> Dict[str, Any]:
    """The provider as the browser may see it: no key, just a hint."""
    out = {k: v for k, v in p.items() if k not in ("api_key", "headers")}
    key = p.get("api_key", "")
    out["has_key"] = bool(key)
    out["key_hint"] = ("…" + key[-4:]) if len(key) >= 8 else ("set" if key else "")
    out["header_names"] = sorted((p.get("headers") or {}).keys())
    out["tasks"] = list(PROTOCOL_TASKS.get(p.get("protocol", ""), ()))
    return out


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────
def snapshot() -> Dict[str, Any]:
    """Deep copy of everything, including keys. Server-side use only."""
    with _lock:
        return copy.deepcopy(_load())


def list_providers() -> List[Dict[str, Any]]:
    return [public_provider(p) for p in snapshot()["providers"]]


def get_provider(provider_id: str) -> Optional[Dict[str, Any]]:
    """Full provider record (with key) or None."""
    for p in snapshot()["providers"]:
        if p["id"] == provider_id:
            return p
    return None


def add_provider(data: Dict[str, Any]) -> Dict[str, Any]:
    with _lock:
        state = _load()
        record = _validate(data)
        state["providers"].append(record)
        _save(state)
        return public_provider(record)


def update_provider(provider_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
    with _lock:
        state = _load()
        for i, p in enumerate(state["providers"]):
            if p["id"] == provider_id:
                record = _validate(data, p)
                state["providers"][i] = record
                _save(state)
                return public_provider(record)
    raise ProviderError("That provider no longer exists")


def delete_provider(provider_id: str) -> None:
    """Remove a provider and reset every route that pointed at it to auto."""
    with _lock:
        state = _load()
        state["providers"] = [p for p in state["providers"] if p["id"] != provider_id]
        for route in state["routes"].values():
            if route["provider_id"] == provider_id:
                route.update(_default_route())
            if route["fallback"] == provider_id:
                route["fallback"] = ""
        _save(state)


def get_routes() -> Dict[str, Dict[str, str]]:
    return snapshot()["routes"]


def set_route(task: str, route: Dict[str, Any]) -> Dict[str, str]:
    """Validate and save the route for one task."""
    if task not in TASKS:
        raise ProviderError(f"Unknown task '{task}'")
    source = str(route.get("source", "auto"))
    if source not in ("auto", "local", "provider"):
        raise ProviderError("source must be auto, local or provider")
    with _lock:
        state = _load()
        known = {p["id"]: p for p in state["providers"]}
        provider_id = str(route.get("provider_id", "") or "")
        fallback = str(route.get("fallback", "") or "")
        if source == "provider":
            prov = known.get(provider_id)
            if not prov:
                raise ProviderError("Choose a provider for this task")
            if task not in PROTOCOL_TASKS.get(prov["protocol"], ()):
                raise ProviderError(f"'{prov['name']}' cannot do the {task} task")
        if fallback:
            fb = known.get(fallback)
            if not fb or task not in PROTOCOL_TASKS.get(fb["protocol"], ()):
                raise ProviderError("The fallback provider cannot do this task")
        clean = {
            "source": source,
            "provider_id": provider_id if source == "provider" else "",
            "model": str(route.get("model", "") or "")[:200],
            "local_model": str(route.get("local_model", "") or "")[:80],
            "fallback": fallback,
        }
        state["routes"][task] = clean
        _save(state)
        return clean


def get_prefs() -> Dict[str, Any]:
    return snapshot()["prefs"]


def set_prefs(changes: Dict[str, Any]) -> Dict[str, Any]:
    with _lock:
        state = _load()
        prefs = state["prefs"]
        if "keep_alive_min" in changes:
            prefs["keep_alive_min"] = min(120, max(0, int(changes["keep_alive_min"])))
        if "serve_enabled" in changes:
            prefs["serve_enabled"] = bool(changes["serve_enabled"])
            if prefs["serve_enabled"] and not prefs.get("serve_key"):
                prefs["serve_key"] = "vs-" + secrets.token_urlsafe(24)
        if changes.get("rotate_serve_key"):
            prefs["serve_key"] = "vs-" + secrets.token_urlsafe(24)
        _save(state)
        return dict(prefs)


def seed_legacy(name: str, url: str, key: str, model: str) -> bool:
    """First run only: show the endpoint Auto-Correct already used as a provider.

    Before the AI hub existed, subtitle proofreading talked to one hosted
    OpenAI-style endpoint chosen in code or environment variables. Importing it
    as a normal provider (and as the `verify` task's fallback) keeps that
    working unchanged, makes it visible and editable, and does nothing once a
    settings file exists. Returns True when something was written.
    """
    with _lock:
        if SETTINGS_PATH.exists() or not url:
            return False
        state = _empty()
        record = _validate({"name": name, "protocol": "openai", "base_url": url, "api_key": key})
        state["providers"].append(record)
        state["routes"]["verify"].update({"fallback": record["id"], "model": model})
        _save(state)
        return True
