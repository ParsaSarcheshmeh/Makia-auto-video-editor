"""The studio's chat models, offered to MakiaChat: which ones can be chosen, and the command that starts one.

Why it exists
-------------
MakiaChat runs its own llama-server (the studio keeps the card for pictures and voices, and asks it to step aside), but a
person choosing a model there should get what the studio gets from the same file: the placement worked out from the
model's own header and the memory free right now (a mixture-of-experts model keeps its experts in RAM, a dense one moves
layers), the catalog entry's options (thinking, draft head), and the flags for an older llama-server build. All of that
lives in `runtimes.llama_command`; this module adds the two things a chat app needs on top of it:

* `listing()`: every installed GGUF chat model of the library, the curated ones, the files dropped into models/ai/llm,
  Hugging Face installs and models found from other programs, each with what the person should know before choosing it
  (mixture of experts or not, size, quantization, thinking, Persian) and where it would run on this computer.
* `launch()`: the command line for one of them, with a context sized for chatting.

The chat context
----------------
A chat with searches and memory needs more room than the studio's batch jobs (their entries say 8-16K), but a bigger
context takes video memory, and on a small card that pushes weights to RAM and slows every word. So the context is 32K
when that keeps the model placed about as well as 16K does, else 16K (`pick_context`).

    listing()["models"][0]["plan"]["headline"]      # "All on the graphics card (2.8 GB)"
    launch("gemma-4-e4b-qat-nvfp4", port=8090)["command"]

`sampling` in a model's description is the catalog entry's own top_p / top_k / repeat_penalty, the settings the studio
sends with its requests to that model.
"""
from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from ai import catalog, runtimes

from . import omni

CHAT_CONTEXTS = (32768, 16384)           # the sizes tried, largest first; a chat with searches needs 16K at the least
SLACK = 0.1                              # a bigger context may move at most a tenth of the layers (at least one) off the card
# The planner's estimate of the cache and compute buffers is off by several hundred MiB for some architectures (Qwen3.5's
# recurrent layers needed about 700 MiB more than it said), so a bigger context is planned with this much extra margin and
# taken only when it still fits: a context that fits on paper but not in fact moves one layer to the processor, which
# halved the speed of a model that fits the card.
CONTEXT_MARGIN = 700
# From best to worst: the order the placement modes (ai/placement.rs) are worth in speed.
MODE_RANK = {"gpu": 0, "moe": 1, "split": 2, "stream": 3, "cpu": 4, "no": 5}
LISTING_TTL = 15.0                       # seconds one listing is reused; a picker opened twice asks the planner once
_QUANT = re.compile(r"(?<![A-Za-z0-9])(NVFP4|MXFP4|IQ\d_[A-Z]+|Q\d_K(?:_[A-Z]+)?|Q\d_\d|BF16|F16|F32)(?![A-Za-z0-9])", re.I)

_cache: Dict[str, Any] = {"at": 0.0, "value": None, "key": 0}
_lock = threading.Lock()


def is_chat_model(entry: Dict[str, Any]) -> bool:
    """Can this entry be chatted with? A llama model that is fully on disk, whose declared job is not only translating or
    watching film (the same rule as `catalog.widen_tasks`: specialists keep their one job)."""
    if entry.get("runtime") != "llama" or entry.get("check") or entry.get("build"):
        return False
    declared = list(entry.get("tasks", []))
    if declared and (all(t == "translate" for t in declared) or all(t == "watch" for t in declared)):
        return False
    try:
        return "model" in catalog.paths(entry) and catalog.is_installed(entry)
    except Exception:  # noqa: BLE001 - an entry with a broken file list is simply not offered
        return False


def _source(entry: Dict[str, Any]) -> str:
    """Where the entry came from: the studio's own list, a file dropped into models/ai/llm, a Hugging Face install, or a
    model another program keeps on this computer."""
    if entry.get("external"):
        return "found"
    if entry.get("custom"):
        return "file"
    if str(entry.get("id", "")).startswith("hf:") or entry.get("installed_from") == "huggingface":
        return "huggingface"
    return "studio"


def _think(entry: Dict[str, Any]) -> str:
    """"off" (never reasons first), "request" (a request can switch it on) or "always" (the template always reasons)."""
    think = entry.get("llama", {}).get("think")
    return "request" if think == "request" else "always" if think else "off"


def _persian(entry: Dict[str, Any]) -> str:
    """"yes", "weak" (tested as poor), "no" (not on its language list) or "unknown" (a file nobody described)."""
    if "fa" in entry.get("weak_languages", []):
        return "weak"
    langs = entry.get("languages", ["*"])
    if "*" not in langs and "fa" not in langs:
        return "no"
    return "unknown" if _source(entry) != "studio" and langs == ["*"] else "yes"


def _quant(entry: Dict[str, Any], model_file: str) -> str:
    found = _QUANT.search(model_file)
    return (entry.get("quant") or (found.group(1).upper() if found else "")).upper()


def _as_good(plan: Dict[str, Any], base: Dict[str, Any]) -> bool:
    """Is `plan` placed about as well as `base`: no worse mode, and not more than SLACK of the layers (one at the least)
    fewer with their experts (a mixture-of-experts model) or their weights (a dense one) on the card. One expert layer of
    38 more in RAM is a few percent of the speed; a model that falls from "all on the card" to "split" is a different model."""
    if MODE_RANK.get(plan.get("mode"), 5) > MODE_RANK.get(base.get("mode"), 5):
        return False
    slack = max(1, round(SLACK * max(1, base.get("layers", 0))))
    return all(base.get(k, 0) - plan.get(k, 0) <= slack for k in ("gpu_expert_layers", "ngl"))


def _room(fit_target: int) -> Tuple[int, int]:
    """(margin, kept) for a caller that wants `fit_target` MiB of the card left free beside its model.

    `kept` is the video memory OmniVoice already holds: it stays on the card, so it is not counted as free (the planner
    counts the studio's engines as memory it can have back, which is right for the studio, which stops them before starting
    another, but not for a model that runs beside the voice). The margin is the caller's figure as it is, on top of that:
    measured here, a model that leaves less than about a gigabyte of the card free, voice included, decodes at half the
    speed (the driver and the desktop then fight over the last memory)."""
    return fit_target, omni.vram_mb()


def pick_context(model_id: str, want: int = CHAT_CONTEXTS[0], fit_target: int = 0, vision: bool = False) -> Tuple[int, Optional[Dict[str, Any]]]:
    """(context, planner reply) for chatting with this model: the largest of CHAT_CONTEXTS up to `want` whose placement
    is about as good as the smallest one's (`_as_good`). The reply is None when the planner cannot be asked (the context is then the
    smallest). A model whose training context is shorter gets that one: the planner clamps it. `fit_target`: the video
    memory (MiB) the caller wants free for the voice (`_room`), which the placement must respect: a cache that fits only
    without it would push a layer to the processor, and one layer there can halve the speed of a model that fits the card.
    `vision`: the placement includes the model's vision projector (when it has one)."""
    ladder = [c for c in CHAT_CONTEXTS if c <= want] or [want]
    margin, keep = _room(fit_target)
    base = runtimes.launch_plan(model_id, vision, ladder[-1], 0, margin, keep)
    if base is None:
        return ladder[-1], None
    for ctx in ladder[:-1]:
        roomy = runtimes.launch_plan(model_id, vision, ctx, 0, margin + CONTEXT_MARGIN, keep)
        if roomy and _as_good(roomy["plan"], base["plan"]):
            # shown and started at the real margin: the extra one only decided
            return int(roomy["ctx"]), runtimes.launch_plan(model_id, vision, ctx, 0, margin, keep) or roomy
    return int(base["ctx"]), base


def summary(plan: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The part of a placement plan a person is shown (numbers, so the page words it in its own language)."""
    if not plan:
        return None
    keys = ("mode", "fit", "moe", "headline", "layers", "experts", "experts_used", "gpu_mb", "ram_mb", "stream_mb", "ctx",
            "gpu_expert_layers", "cpu_expert_layers", "notes")
    return {k: plan[k] for k in keys if k in plan}


def describe(entry: Dict[str, Any], plan: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """One model as the picker shows it."""
    files = catalog.paths(entry)
    abilities = entry.get("abilities") if isinstance(entry.get("abilities"), dict) else {}
    return {
        "id": entry["id"], "name": entry["name"], "family": entry.get("family", ""), "source": _source(entry),
        "moe": bool(entry.get("moe") or abilities.get("moe") or (plan or {}).get("moe")),
        "active_b": entry.get("active_b") or abilities.get("active_b") or None,
        "params_b": abilities.get("params_b") or None,
        "size_gb": round(files["model"].stat().st_size / 1e9, 2),
        "quant": _quant(entry, files["model"].name), "vision": "mmproj" in files, "hears": catalog.hears(entry),
        "think": _think(entry), "persian": _persian(entry), "languages": entry.get("languages", ["*"]),
        "context": abilities.get("context") or None, "recommended": bool(entry.get("recommended")),
        "license": entry.get("license", ""), "note": entry.get("note", ""), "plan": summary(plan),
        "sampling": {k: entry.get("llama", {})[k] for k in ("top_p", "top_k", "repeat_penalty") if k in entry.get("llama", {})},
    }


def listing(fit_target: int = 0) -> Dict[str, Any]:
    """Every chat model that can be chosen, each placed as it would start right now with `fit_target` MiB of the card kept
    free. Reused for LISTING_TTL seconds."""
    with _lock:
        if _cache["value"] is not None and _cache["key"] == fit_target and time.time() - _cache["at"] < LISTING_TTL:
            return _cache["value"]
    entries = [e for e in catalog.all_entries() if is_chat_model(e)]

    def one(entry: Dict[str, Any]) -> Dict[str, Any]:
        return describe(entry, ((pick_context(entry["id"], fit_target=fit_target))[1] or {}).get("plan"))

    with ThreadPoolExecutor(max_workers=6) as pool:
        models = list(pool.map(one, entries))
    models.sort(key=lambda m: (not m["recommended"], m["name"].lower()))
    value = {"models": models, "contexts": list(CHAT_CONTEXTS)}
    with _lock:
        _cache.update(at=time.time(), value=value, key=fit_target)
    return value


def launch(model_id: str, port: int, attempt: int = 0, want: int = CHAT_CONTEXTS[0], slots: int = 1, fit_target: int = 0,
           vision: bool = False) -> Dict[str, Any]:
    """The command that starts `model_id` as a chat server on `port`, with the studio's own settings for it.

    `want`: the largest context the caller would use; `slots`: simultaneous requests (0 = what the entry says);
    `attempt` > 0: a retry after a start that ran out of memory (smaller context, wider margin); `fit_target`: MiB of the
    card to keep free beside the model (pick_context); `vision`: start it with its vision projector too, when it has one (the
    placement then leaves room for it). Raises LookupError for a model that is not a chat model of this library, and
    EngineError when it cannot run here."""
    entry = catalog.get(model_id)
    if not entry or not is_chat_model(entry):
        raise LookupError("That model is not installed in the video studio")
    ctx, _ = pick_context(model_id, want, fit_target, vision)
    margin, keep = _room(fit_target)
    command, ctx, plan = runtimes.llama_command(model_id, vision, ctx, attempt, port, slots=slots or None, fit_target=margin,
                                                keep_vram=keep)
    if plan and plan.get("mode") == "no":
        raise runtimes.EngineError(f"{entry['name']} does not fit this computer: {plan.get('headline', '')}")
    return {"command": command, "ctx": ctx, "plan": summary(plan), "model": describe(entry, plan)}
