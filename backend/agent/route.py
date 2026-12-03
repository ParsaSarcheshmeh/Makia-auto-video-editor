"""The agent's model, wired into the AI hub as an ordinary provider.

The chat agent needs a model that can call tools (editing) and see pictures
(look_at). On this machine that is "Polystrata (Inkling 2 Mini)", served
OpenAI-compatible at 127.0.0.1:18000 with the model id `inkling-2-mini`.

`ensure_route()` makes that server a saved provider once, routes the `agent`
and `thumbtext` tasks to it, and does nothing on every later call, so the AI
hub's own screens can show and change it like any provider. `probe()` answers
"is it up, and which model does it have" without changing anything.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from ai import clients, store

BASE_URL = "http://127.0.0.1:18000/v1"
MODEL = "inkling-2-mini"
NAME = "Polystrata (Inkling 2 Mini)"
TASKS = ("agent", "thumbtext")

# Where the local engines usually listen. Each serves an OpenAI-compatible `/v1`; a port with nothing on it refuses
# at once, so trying all of them is quick. The same Inkling file is named differently by each engine ("inkling-2-mini"
# in Maya and PolyStrata, the GGUF file name in llama.cpp), so discovery matches the model id, not the port.
ENGINE_PORTS = (18000, 8092, 8091)


def discover() -> Optional[Dict[str, Any]]:
    """The first local engine offering an Inkling model: `{"base_url", "model", "ms"}`, or None.

    Reading the endpoint from the engine's own model list is what lets the same button connect to Maya, PolyStrata
    or a plain llama.cpp (IQ2_M and lower included): the saved provider then carries that engine's own model id.
    """
    for port in ENGINE_PORTS:
        base_url = f"http://127.0.0.1:{port}/v1"
        found = clients.probe(clients.Conn(base_url=base_url, protocol="openai", label=f"local engine :{port}", timeout=1.5))
        if not found.get("ok"):
            continue
        model = next((m for m in found.get("models") or [] if "inkling" in str(m).lower()), None)
        if model:
            return {"base_url": base_url, "model": model, "ms": found.get("ms", 0), "label": f"Inkling on port {port}"}
    return None


def _endpoint(base_url: Optional[str] = None, model: Optional[str] = None) -> Tuple[str, str]:
    """The endpoint to use now: what the caller gave, or the module's own.

    Read at call time, not bound as a default argument, so pointing the agent somewhere else (a test, a machine on
    the network, another port) is just setting `BASE_URL` / `MODEL` on this module.
    """
    return (base_url or BASE_URL), (model or MODEL)


def _record(base_url: Optional[str] = None, model: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The saved provider for this endpoint, if it was added before (keys and headers included)."""
    base_url, _m = _endpoint(base_url, model)
    for p in store.snapshot()["providers"]:
        if p.get("protocol") == "openai" and p.get("base_url", "").rstrip("/") == base_url.rstrip("/"):
            return p
    return None


def ensure_route(base_url: Optional[str] = None, model: Optional[str] = None,
                 name: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
    """Register the local agent server and point the agent tasks at it. Safe to call any number of times.

    Without `force`, only routes still on "auto" (with no fallback) are pointed here, so a model the person picked
    in AI Models is never replaced behind their back. `force` is for the explicit "Connect local Inkling" click,
    which is also how a second engine (PolyStrata on its port, say) takes over from one that stopped answering.

    Returns `{"provider": <public provider>, "model": model}`. Raises `store.ProviderError` only when the
    saved settings could not be written; a server that is simply switched off is still registered (probe()
    tells the caller it is down).
    """
    base_url, model = _endpoint(base_url, model)
    prov = _record(base_url, model)
    if prov is None:
        public = store.add_provider({"name": name or NAME, "protocol": "openai", "base_url": base_url, "timeout": 300})
        prov = _record(base_url, model) or {}
        created = True
    else:
        public = store.public_provider(prov)
        created = False
    routes = store.get_routes()
    for task in TASKS:
        current = routes.get(task) or {}
        if force or (current.get("source", "auto") == "auto" and not current.get("fallback")):
            store.set_route(task, {"source": "provider", "provider_id": prov["id"], "model": model})
    return {"provider": public, "model": model, "created": created, "base_url": base_url}


def probe(base_url: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
    """Is the agent server up? `{"ok", "ms", "models", "has_model", "message"}`; never raises."""
    base_url, model = _endpoint(base_url, model)
    conn = clients.Conn(base_url=base_url, protocol="openai", label=NAME, timeout=10)
    out = clients.probe(conn)
    out["has_model"] = model in (out.get("models") or [])
    if out.get("ok") and not out["has_model"]:
        out["ok"] = False
        out["message"] = f"The server is up but does not offer '{model}'"
    return out


def status() -> Dict[str, Any]:
    """What the UI needs: the saved provider (if any), the current route, and a live probe."""
    prov = _record()
    route = store.get_routes().get("agent") or {}
    return {"provider": store.public_provider(prov) if prov else None, "route": route, "probe": probe()}
