"""Who answers this task?

`resolve(task, language)` reads the saved route for the task and returns a
`Target`: either a saved provider (any HTTP server) or a local model.

Route sources:
    provider  the provider the user picked for this task;
    local     the local model the user picked;
    auto      the best *installed* local model for the task, preferring one
              that officially supports the content's language (so Persian
              proofreading does not land on a model that never saw Persian).

`Target.session()` yields a ready `Conn`. For a local llama model that is
where the engine is started (and kept alive for the duration of the block);
for a provider it is just the saved address and key.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from . import catalog, clients, runtimes, store


class NoRoute(RuntimeError):
    """No provider or local model can do this task; the message says how to fix it."""


# Preferred local models per task, best first. `auto` takes the first one that
# is installed and speaks the language.
PREFERENCE: Dict[str, List[str]] = {
    # Shenava-Koochik is Persian only; `transcribe.run` keeps Whisper for every other language.
    "transcribe": ["shenava-koochik", "whisper-large-v3-turbo", "whisper-small"],
    # Gemma first for proofreading: it is the only small model here with Persian in
    # its official language list, and verification is the task Persian matters for.
    # The E2B QAT build leads because it is the one that stays small enough to share
    # an 8 GB card with the desktop.
    "verify": ["gemma-4-e4b-qat-nvfp4", "gemma-4-e4b-qat", "gemma-4-e2b-qat", "gemma-4-e4b", "qwen3.5-4b", "lfm2.5-8b-a1b"],
    "emphasis": ["gemma-4-e4b-qat-nvfp4", "gemma-4-e4b-qat", "gemma-4-e2b-qat", "qwen3.5-4b", "lfm2.5-8b-a1b", "gemma-4-e4b"],
    "translate": ["hy-mt2-7b", "hy-mt2-1.8b", "gemma-4-e2b-qat", "gemma-4-e4b", "qwen3.5-4b"],
    "ideas": ["gemma-4-e4b-qat-nvfp4", "gemma-4-e4b-qat", "gemma-4-e2b-qat", "qwen3.5-4b", "lfm2.5-8b-a1b", "gemma-4-e4b"],
    "effects": ["gemma-4-e4b-qat-nvfp4", "gemma-4-e4b-qat", "gemma-4-e2b-qat", "qwen3.5-4b", "lfm2.5-8b-a1b", "gemma-4-e4b"],
    # Qwen3.5 reads video, so it follows Gemma; the dedicated Qwen3-VL models come
    # last for the case where both miss dense on-screen text.
    "vision": ["gemma-4-e4b-qat-nvfp4", "gemma-4-e4b-qat", "gemma-4-e2b-qat", "qwen3.5-4b", "gemma-4-e4b", "qwen3-vl-4b", "qwen3.6-35b-a3b"],
    # Auto Edit plans AND looks at pictures, so only models that can see are listed.
    # Gemma 4 E4B QAT first: ONE model reads and writes the Persian, plans the edit, checks the plan and judges the pictures, so no
    # model is swapped in the middle of a job. E2B (smaller, same family) takes over when E4B is not installed.
    "autoedit": ["gemma-4-e4b-qat-nvfp4", "gemma-4-e4b-qat", "gemma-4-e2b-qat", "gemma-4-e4b", "qwen3.5-4b"],
    # Planning (where pictures and zooms go) is the same model as "autoedit" when E4B is there; without it Qwen3.5 4B plans
    # (installed as "hf:unsloth/Qwen3.5-4B-GGUF" or the catalog's "qwen3.5-4b") and Gemma E2B does the Persian. It is asked with
    # no language (see brain.plan_json).
    "plan": ["gemma-4-e4b-qat-nvfp4", "gemma-4-e4b-qat", "hf:unsloth/Qwen3.5-4B-GGUF", "qwen3.5-4b", "gemma-4-e2b-qat", "gemma-4-e4b"],
    # Watching the video itself (when is something SEEN): only a model trained for temporal grounding answers in usable seconds.
    "watch": ["timelens2-2b"],
    # YuE2 first (the better model by benchmark); music.generate falls back to ACE-Step when YuE2 keeps putting a voice in.
    "music": ["yue2-3b", "acestep-turbo", "acestep-turbo-lite"],
    "image": ["flux3-klein", "qwen-image-2.1-turbo", "z-image-turbo", "flux2-klein-4b", "qwen-image-2.1"],
    # Assistant calls editing tools and can inspect frames. Thumbnail headlines only need text.
    "agent": ["gemma-4-e2b-qat", "gemma-4-e4b-qat", "qwen3.5-4b"],
    "thumbtext": ["gemma-4-e2b-qat", "gemma-4-e4b-qat", "qwen3.5-4b"],
}


# Tasks whose prompts are long (the director sees dozens of numbered lines at once): the local model needs at least this
# many tokens of context, whatever the entry says. A server already loaded with more answers them without a restart.
MIN_CTX: Dict[str, int] = {"autoedit": 12288, "plan": 12288}


@dataclass
class Target:
    task: str
    kind: str                       # "local" | "provider"
    label: str
    model: str = ""                 # provider model name, or catalog id for local
    protocol: str = "openai"
    provider: Optional[Dict[str, Any]] = None
    entry: Optional[Dict[str, Any]] = None
    warning: str = ""
    sampling: Dict[str, Any] = field(default_factory=dict)

    @property
    def supports_vision(self) -> Optional[bool]:
        """Managed models declare a projector. External providers may omit capability metadata."""
        if self.kind != "local":
            return None
        return any(spec.get("role") == "mmproj" for spec in (self.entry or {}).get("files", []))

    def meta(self) -> Dict[str, Any]:
        return {"kind": self.kind, "label": self.label, "model": self.model, "warning": self.warning}

    def conn_for_provider(self) -> clients.Conn:
        p = self.provider or {}
        return clients.Conn(base_url=p["base_url"], api_key=p.get("api_key", ""), headers=p.get("headers", {}),
                            verify_tls=p.get("verify_tls", True), timeout=p.get("timeout", 120.0),
                            protocol=p.get("protocol", "openai"), label=p.get("name", ""))

    @contextlib.contextmanager
    def session(self, vision: bool = False) -> Iterator[clients.Conn]:
        """Yield a connection; starts the local engine first if needed."""
        if self.kind == "provider":
            yield self.conn_for_provider()
            return
        if not self.entry or self.entry["runtime"] != "llama":
            raise NoRoute(f"'{self.label}' is not a chat model")
        with runtimes.llama.run(self.entry["id"], vision=vision, min_ctx=MIN_CTX.get(self.task, 0)) as base:
            yield clients.Conn(base_url=base, protocol="openai", label=self.label, timeout=600.0, local=True)


def _provider_target(task: str, provider_id: str, model: str) -> Target:
    prov = store.get_provider(provider_id)
    if not prov or not prov.get("enabled", True):
        raise NoRoute("The provider chosen for this task was removed or switched off. Pick another in AI Models.")
    if task not in store.PROTOCOL_TASKS.get(prov["protocol"], ()):
        raise NoRoute(f"'{prov['name']}' cannot do the {task} task.")
    label = f"{prov['name']}" + (f" · {model}" if model else "")
    return Target(task=task, kind="provider", label=label, model=model, protocol=prov["protocol"], provider=prov)


def _local_target(task: str, entry: Dict[str, Any], language: Optional[str]) -> Target:
    warning = ""
    if language and not catalog.speaks(entry, language):
        if language.split("-")[0] in entry.get("weak_languages", []):
            warning = f"{entry['name']} is weak at '{language}' (small model); a stronger model or provider will do better."
        else:
            warning = f"{entry['name']} does not officially support '{language}'; results may be weak."
    return Target(task=task, kind="local", label=entry["name"], model=entry["id"], protocol="local",
                  entry=entry, warning=warning, sampling=_sampling(entry))


def _sampling(entry: Dict[str, Any]) -> Dict[str, Any]:
    opts = entry.get("llama", {})
    out = {k: opts[k] for k in ("top_p", "top_k") if k in opts}
    if "repeat_penalty" in opts:
        out["repeat_penalty"] = opts["repeat_penalty"]
    return out


def pick_local(task: str, language: Optional[str] = None) -> Optional[Target]:
    """Best installed local model for the task, language-aware."""
    installed = {e["id"]: e for e in catalog.for_task(task, installed_only=True)}
    ordered = [installed[i] for i in PREFERENCE.get(task, []) if i in installed]
    unlisted = [e for i, e in installed.items() if i not in PREFERENCE.get(task, [])]
    if task == "agent":
        # Discovered models have no quality ranking. Prefer smaller known downloads over discovery order.
        unlisted.sort(key=lambda e: float(e["size_gb"]) if (e.get("size_gb") or 0) > 0 else float("inf"))
    ordered += unlisted
    speaking = [e for e in ordered if catalog.speaks(e, language or "")]
    chosen = (speaking or ordered or [None])[0]
    return _local_target(task, chosen, language) if chosen else None


def resolve(task: str, language: Optional[str] = None) -> Target:
    """The Target for a task, or NoRoute with instructions."""
    route = store.get_routes().get(task) or {}
    source = route.get("source", "auto")
    if source == "provider":
        return _provider_target(task, route.get("provider_id", ""), route.get("model", ""))
    if source == "local":
        entry = catalog.get(route.get("local_model", ""))
        if entry and catalog.is_installed(entry):
            return _local_target(task, entry, language)
        raise NoRoute("The local model chosen for this task is not installed. Pick another in AI Models.")
    local = pick_local(task, language)
    if local:
        return local
    fallback = route.get("fallback", "")
    if fallback:
        return _provider_target(task, fallback, route.get("model", ""))
    raise NoRoute(f"No model is set up for '{task}'. Open AI Models and download one, or add a provider.")


def fallback_target(task: str) -> Optional[Target]:
    """The provider to try if the first choice fails, if the user set one."""
    route = store.get_routes().get(task) or {}
    fb = route.get("fallback", "")
    if not fb:
        return None
    try:
        return _provider_target(task, fb, route.get("model", ""))
    except NoRoute:
        return None


def describe(task: str, language: Optional[str] = None) -> Dict[str, Any]:
    """What would answer right now (for the UI), without starting anything."""
    try:
        t = resolve(task, language)
        return {"ok": True, **t.meta()}
    except NoRoute as exc:
        return {"ok": False, "message": str(exc)}
