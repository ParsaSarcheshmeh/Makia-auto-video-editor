"""Installing any Hugging Face model the user picks.

The curated `catalog.py` list is fixed; this is the other half — whatever the
browser in `hf.py` finds, this turns into a real model the runtimes can load.

How a picked repository becomes a model:

    choice     the browser offers one entry per quantization ("UD-Q4_K_XL"), not
               one per file; picking one expands to every shard that
               quantization needs (see `gguf.py` — a split model is several
               files and all of them are required)
    section    decides the engine: llama.cpp / stable-diffusion.cpp /
               faster-whisper, and therefore which files are required
    paths      written under models/ai/hf/<author>--<name>/<quant>/, a folder of
               their own, so an installed model can never overwrite a curated
               one and two quantizations of one model never mix
    registry   recorded in models/ai/installed_hf.json, which catalog.py reads
               back, so after a restart the model is still there

Only the *catalog* decides what may be downloaded; the browser never sends a
URL, only a repository name and a quantization label, which are turned into URLs
here and checked against the allowed hosts by `download.py`.
"""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import catalog, download, gguf, hf, machine

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models" / "ai"
HF_ROOT = MODELS_DIR / "hf"
REGISTRY = MODELS_DIR / "installed_hf.json"

_lock = threading.Lock()

# llama.cpp context: models with a huge window would eat the GPU, so the
# installed value is capped and can be raised later by hand.
_CTX_CAP = 32768
_DEFAULT_CTX = 8192


class InstallError(RuntimeError):
    """The picked repository cannot be installed; the message says why."""


# ─────────────────────────────────────────────────────────────
# The registry
# ─────────────────────────────────────────────────────────────
def _slug(repo: str) -> str:
    """'unsloth/Qwen3.5-4B-GGUF' -> 'unsloth--Qwen3.5-4B-GGUF' (one folder each)."""
    return re.sub(r"[^A-Za-z0-9._-]", "-", repo.replace("/", "--"))


def load() -> List[Dict[str, Any]]:
    try:
        data = json.loads(REGISTRY.read_text())
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save(entries: List[Dict[str, Any]]) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, indent=2))
    tmp.replace(REGISTRY)


def entries() -> List[Dict[str, Any]]:
    """Every installed Hugging Face model, as catalog entries.

    Each entry carries the download still running for it, or None once it has
    finished. The browser polls this list to drive its progress bar, so an entry
    without that field would look finished from the first poll and the bar would
    never move again.
    """
    return [{**e, "tasks": _with_plan(e.get("tasks", [])), "download": download.get(e["id"])} for e in load()]


def _with_plan(tasks: List[str]) -> List[str]:
    """Models installed before the "plan" task existed: a chat or vision model can plan too (hf.SECTION_TASKS lists it for new installs)."""
    return tasks if "plan" in tasks or not ({"verify", "vision", "ideas"} & set(tasks)) else [*tasks, "plan"]


# ─────────────────────────────────────────────────────────────
# Building an entry
# ─────────────────────────────────────────────────────────────
def _quant_of(filename: str) -> str:
    """'Qwen3.5-4B-Q4_K_M.gguf' -> 'Q4_K_M' (the label people search by)."""
    m = re.search(r"[._-]((?:IQ|Q|BF|F)\d[\w]*)(?:\.gguf)?$", filename)
    return m.group(1) if m else ""


def _ctx_for(repo: str) -> int:
    """Read the model's real context window from its config, capped."""
    try:
        r = hf._client.get(f"{hf.HF}/{repo}/raw/main/config.json")
        if r.status_code == 200:
            cfg = r.json()
            for key in ("max_position_embeddings", "n_positions", "seq_length", "sliding_window"):
                v = cfg.get(key)
                if isinstance(v, int) and v > 0:
                    return min(v, _CTX_CAP)
            # Nested text config (multimodal models keep it one level down).
            for sub in ("text_config", "llm_config"):
                v = (cfg.get(sub) or {}).get("max_position_embeddings")
                if isinstance(v, int) and v > 0:
                    return min(v, _CTX_CAP)
    except Exception:
        pass
    return _DEFAULT_CTX


def _thinking_model(repo: str, tags: List[str]) -> bool:
    """Reasoning models answer better with thinking on; small ones get slower."""
    hay = (repo + " " + " ".join(tags)).lower()
    return any(k in hay for k in ("reasoning", "thinking", "-r1", "deepseek-r", "magistral", "qwen3"))


def _local_name(slug: str, filename: str) -> str:
    """Keep the last path segment, namespaced, so two models never collide."""
    tail = filename.split("/")[-1]
    return f"{slug}/{tail}"


# Image families whose GGUF repository does not carry the VAE. These are the
# official Comfy-Org copies, the same ones the curated catalog uses.
_VAE_FALLBACK: Dict[str, Dict[str, Any]] = {
    "zimage": {"repo": "Comfy-Org/z_image_turbo", "name": "split_files/vae/ae.safetensors", "size_gb": 0.34},
    "flux2": {"repo": "Comfy-Org/flux2-dev", "name": "split_files/vae/flux2-vae.safetensors", "size_gb": 0.34},
    "qwenimage": {"repo": "Comfy-Org/Qwen-Image-2.1", "name": "vae/qwen_image_2.1_vae_bf16.safetensors", "size_gb": 0.68},
}


def _fallback_vae(repo: str) -> Optional[Dict[str, Any]]:
    """The VAE for this image model, when its own repository does not ship one."""
    fam = hf.family_of(repo)
    spec = _VAE_FALLBACK.get((fam or {}).get("key", ""))
    if not spec:
        return None
    return {"role": "vae", "path": f"_shared/{spec['name'].split('/')[-1]}",
            "url": f"{hf.HF}/{spec['repo']}/resolve/main/{spec['name']}",
            "size_gb": spec["size_gb"], "alt": "", "_required": True, "_source": spec["name"]}


def build(repo: str, choice: str = "", *, section: str = "", context: int = 0,
          thinking: Optional[bool] = None, disk_free_gb: float = 0.0) -> Dict[str, Any]:
    """Turn a repository plus the user's choice into a catalog entry.

    `choice` is the quantization label the user picked ("UD-Q4_K_XL"), which is
    what `model_info` offers. It expands to *every file in that group*: a sharded
    quantization is four or six files that must all be present, under exactly the
    names llama.cpp expects beside each other, so downloading only shard 1 would
    produce a model that fails to load with an error nobody can act on.

    Every other file the section requires is added automatically, so a vision
    model always arrives with its projector and an image model with its VAE.
    """
    info = hf.model_info(repo, disk_free_gb=disk_free_gb)
    if not info.get("ok"):
        raise InstallError(info.get("error") or f"Could not read {repo} from Hugging Face.")

    files = info["files"]
    if not files:
        raise InstallError("This repository has no files listed on Hugging Face.")
    sec = section or info["section"]
    if sec not in ("chat", "translate", "vision", "image", "speech"):
        raise InstallError(
            info.get("needs") or info.get("reason") or "The studio has no engine that can run this model.")

    choices = info.get("choices") or []
    picked = _find_choice(choices, choice)
    if not picked:
        if choices:
            labels = ", ".join(c["label"] for c in choices[:6])
            raise InstallError(
                f"Pick one of the quantizations this repository offers: {labels}.")
        raise InstallError("This repository has no usable weight file in a format the studio can load.")

    slug = _slug(repo)
    runtime = {"chat": "llama", "translate": "llama", "vision": "llama",
               "image": "sd", "speech": "whisper"}[sec]
    # Sharded weights keep their folder: `UD-Q4_K_XL/` in the repository becomes
    # `UD-Q4_K_XL/` here, so two quantizations of one model never mix, and the
    # shard file names stay exactly as llama.cpp expects to find them.
    folder = f"{slug}/{picked['label']}"

    def spec(f: Dict[str, Any], role: str) -> Dict[str, Any]:
        return {"role": role, "path": f"{folder}/{f['name'].rsplit('/', 1)[-1]}",
                "url": f"{hf.HF}/{repo}/resolve/main/{f['name']}",
                "size_gb": round((f.get("size") or 0) / 1e9, 3), "alt": ""}

    specs: List[Dict[str, Any]] = []

    if runtime == "llama":
        # All shards of the chosen quantization, shard 1 first: `catalog.paths()`
        # takes the first file of a role, and that is the file llama-server is
        # pointed at. The rest just have to sit beside it.
        parts = list(picked["files"])
        first = gguf.first_shard(parts)
        specs.append(spec(first, "model"))
        specs.extend(spec(f, "model") for f in parts if f is not first)
        for f in info.get("required", []):
            if f["role"] == "mmproj":
                specs.append({**spec(f, "mmproj"), "path": f"{slug}/{f['name'].rsplit('/', 1)[-1]}"})
            else:
                specs.append(spec(f, f["role"]))
        if sec == "vision" and not any(s["role"] == "mmproj" for s in specs):
            raise InstallError("This repository has no vision projector (mmproj), so it cannot read images.")
    elif runtime == "speech":
        for f in info.get("required", []):
            specs.append({**spec(f, f["role"]), "path": f"{slug}/{f['name']}"})
        if not any(s["role"] == "model" for s in specs):
            raise InstallError("A faster-whisper model needs a model.bin file; this repository has none.")
    else:  # image
        specs.append(spec(gguf.first_shard(picked["files"]), "diffusion"))
        specs.extend(spec(f, "diffusion") for f in picked["files"]
                      if f is not gguf.first_shard(picked["files"]))
        vaes = [f for f in info.get("required", []) if f["role"] == "vae"]
        if vaes:
            for v in vaes:
                specs.append({**spec(v, "vae"), "path": f"{slug}/{v['name'].rsplit('/', 1)[-1]}"})
        else:
            # Most GGUF image repos ship the model only; the VAE lives in the
            # matching Comfy-Org repository, and the text encoder is the same
            # one the curated image models already use.
            fallback = _fallback_vae(repo)
            if not fallback:
                raise InstallError(
                    "This repository has no VAE and no known VAE is mapped for this model family, so the "
                    "picture cannot be decoded. Install a repository that ships its VAE.")
            specs.append(fallback)
            encoder = catalog.get("qwen3-4b-instruct")
            if encoder:
                specs.extend({**s, "role": "llm"} for s in encoder["files"])

    if not specs:
        raise InstallError("Nothing to download: this repository has no file the studio can use.")

    tasks = list(hf.SECTION_TASKS[sec])
    abilities = info.get("abilities") or {}
    if runtime == "llama" and any(s["role"] == "mmproj" for s in specs):
        tasks = sorted(set(tasks) | set(hf.SECTION_TASKS["vision"]))
    entry: Dict[str, Any] = {
        "id": f"hf:{repo}", "name": repo.split("/")[-1], "runtime": runtime,
        "tasks": tasks, "section": sec,
        "size_gb": round(sum(s["size_gb"] for s in specs), 2),
        "languages": info.get("languages") or ["*"], "recommended": False,
        "license": info.get("license", ""), "family": info.get("family", ""),
        "note": (info.get("summary") or info.get("reason") or "")[:300],
        "files": specs,
        "source": repo, "installed_from": "huggingface", "quant": picked["label"],
        "hf_section": sec,
    }
    if abilities:
        entry["abilities"] = {k: v for k, v in abilities.items() if k != "list"}
        entry["moe"] = bool(abilities.get("moe"))
        if abilities.get("active_b"):
            entry["active_b"] = abilities["active_b"]
    if runtime == "llama":
        entry["llama"] = {
            "ctx": context or _ctx_for(repo),
            "think": _thinking_model(repo, []) if thinking is None else thinking,
        }
    return entry


def _find_choice(choices: List[Dict[str, Any]], wanted: str) -> Optional[Dict[str, Any]]:
    """The chosen quantization, matched by label.

    The browser sends the label it was shown, but a file name is accepted too:
    an older bookmarked request, or a hand-written call, may name a shard, and
    finding the group that shard belongs to is better than refusing.
    """
    if not wanted:
        return choices[0] if choices else None
    for c in choices:
        if c["label"] == wanted:
            return c
    for c in choices:
        if any(f["name"] == wanted or f["name"].endswith("/" + wanted) for f in c["files"]):
            return c
    lowered = wanted.lower()
    for c in choices:
        if c["label"].lower() == lowered:
            return c
    return None


# ─────────────────────────────────────────────────────────────
# Install / remove
# ─────────────────────────────────────────────────────────────
def add(repo: str, choice: str = "", **kw: Any) -> Dict[str, Any]:
    """Validate, register and start downloading a repository."""
    entry = build(repo, choice, **kw)
    with _lock:
        kept = [e for e in load() if e["id"] != entry["id"]]
        kept.append(entry)
        _save(kept)
    job = download.start(
        entry["id"],
        [(s["url"], MODELS_DIR / s["path"]) for s in entry["files"]],
    )
    return {"entry": _public(entry), "download": job}


def remove(repo_or_id: str) -> Dict[str, Any]:
    """Forget an installed model and delete its files."""
    model_id = repo_or_id if repo_or_id.startswith("hf:") else f"hf:{repo_or_id}"
    with _lock:
        kept = [e for e in load() if e["id"] != model_id]
        if len(kept) == len(load()):
            raise KeyError("Unknown model")
        gone = next(e for e in load() if e["id"] == model_id)
        _save(kept)
    freed = 0
    for spec in gone["files"]:
        p = MODELS_DIR / spec["path"]
        if p.exists():
            freed += p.stat().st_size
            p.unlink()
        p.with_name(p.name + ".part").unlink(missing_ok=True)
    folder = HF_ROOT / _slug(gone.get("source", ""))
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
    return {"id": model_id, "freed_bytes": freed}


def _public(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in entry.items() if k != "files"} | {
        "files": [{"path": s["path"], "role": s["role"], "size_gb": s["size_gb"]} for s in entry["files"]]}


def upgrades() -> List[Dict[str, Any]]:
    """Installed models whose family has moved on, newest first.

    This is the "Qwen3 4B is old, Qwen3.8 exists" check: it compares the
    generation of each installed model against the family's current one and
    suggests a GGUF repository for the newer generation.

    The current generation comes from the hub, not from a table in this file, so
    a release nobody here has heard of is still reported. The ladder is refreshed
    once for the whole call and every model compares against the same answer; the
    per-model search for a replacement runs in parallel, because this is a
    screen the user is waiting on and each search is a slow round trip.
    """
    hf.refresh_ladders()

    def repo_of(entry: Dict[str, Any]) -> str:
        return hf.curated_repo(entry)

    def row_for(entry: Dict[str, Any], src: str) -> Optional[Dict[str, Any]]:
        status = hf.version_status(src)
        if not status.get("known") or status.get("is_latest"):
            return None
        return {
            "id": entry["id"], "name": entry["name"],
            "section": entry.get("section") or (entry.get("tasks") or [""])[0],
            "have": status.get("generation", ""), "latest": status.get("latest", ""),
            "family": status.get("family", ""), "note": status.get("note", ""),
            "newer": status.get("newer", []), "status": status, "entry": entry,
        }

    pending: List[Dict[str, Any]] = []
    for entry in entries() + [e for e in catalog.CATALOG
                              if e["id"] not in {x["id"] for x in entries()}]:
        row = row_for(entry, repo_of(entry))
        if row:
            pending.append(row)

    def fill(row: Dict[str, Any]) -> None:
        row["suggestion"] = _suggest(row["entry"], row["status"])

    if pending:
        with ThreadPoolExecutor(max_workers=min(6, len(pending))) as pool:
            list(pool.map(fill, pending))
    # The newest generation first: that is the one worth acting on.
    pending.sort(key=lambda r: (r["family"], r["have"]))
    for row in pending:
        row.pop("status", None)
        row.pop("entry", None)
    return pending


def _suggest(entry: Dict[str, Any], status: Dict[str, Any]) -> Dict[str, Any]:
    """A concrete GGUF repository for the newer generation.

    Two passes, and the order matters.

    The first asks the hub for the *same model* one generation on, by rewriting
    the name of what is already installed (`Qwen3-4B` -> `Qwen3.5-4B`) and
    checking the handful of places the official converters publish. That gives a
    build of the identical model at the identical size, which is what someone
    running a 4B on an 8 GB card actually needs, and it cannot land on a stranger's
    fine-tune because the name is constructed, not ranked.

    The second is a plain search, for the case where the new generation never
    shipped that size — there is no 4B of Qwen3.8 — and something in the line is
    still better than being told nothing changed.
    """
    family = status.get("family", "")
    if not family:
        return {}
    src = entry.get("source") or entry.get("id", "")

    # Official builds of the same model, newest generation first.
    for generation in reversed(status.get("newer") or []):
        found = hf.upgrade_repo(src, generation)
        if found:
            found.setdefault("source", "official")
            return found

    fam = hf.family_of(src) if src else None
    size = (fam or {}).get("size", "")
    if size and size == status.get("generation"):
        size = ""
    targets = list(reversed(status.get("newer") or [status.get("latest", "")]))

    found: List[Tuple[int, int, int, Dict[str, Any]]] = []
    seen: set = set()
    lock = threading.Lock()

    jobs: List[Tuple[str, str]] = []
    for generation in targets:
        jobs.append((generation, size))
        if size:
            jobs.append((generation, ""))

    def attempt(job: Tuple[str, str]) -> None:
        generation, want = job
        query = " ".join(x for x in (family, generation, want, "GGUF") if x)
        for m in hf._search_api(query, limit=15):
            row = hf._row(m)
            if not row["gguf"] or row["section"] == "other" or hf.is_finetune(row["id"]):
                continue
            other = hf.family_of(row["id"])
            if not other or other.get("generation") != generation:
                continue
            # Three tiers, and they are not interchangeable: a model of exactly
            # the size the user has, the fallback search where no size was asked
            # for at all, and a different size that was asked for and missed.
            if want:
                exact = other.get("size") == size
                tier, how = (0, "same") if exact else (2, "different")
            else:
                exact, tier, how = False, 1, "any"
            with lock:
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                found.append((tier, targets.index(generation), hf.publish_rank(row["id"]),
                              {"repo": row["id"], "downloads": row["downloads"],
                               "generation": generation, "size": other.get("size", ""),
                               "size_match": how, "same_size": exact, "source": "search"}))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(attempt, jobs[:6]))
    if not found:
        return {}
    found.sort(key=lambda t: (t[0], t[1], t[2], -t[3]["downloads"]))
    return found[0][3]
