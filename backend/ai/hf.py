"""Browsing Hugging Face: search, classification, version checks and benchmarks.

The curated catalog in `catalog.py` covers a handful of models the studio knows
well. This module is the other half: it lets the user search the whole of
Hugging Face, see what each model is for, what it scores, and whether a newer
version of the same family already exists — then download it into the same
folders the curated models use, so the runtimes pick it up unchanged.

Everything here is read-only and cached: the network is only touched when the
cache is cold, because model cards are large and the hub is slow.

The four jobs:

    search()      one query -> rows for the browser list
    classify()    a model's tags/files -> which studio section it belongs to
    newer_version()  "you have Qwen3 4B; Qwen3.5 4B exists" -> the upgrade
    benchmarks()  the model card's comparison table -> [{benchmark, score}]

Nothing in here decides what to download; `install.py` does that from the file
list the user picks.
"""
from __future__ import annotations

import html
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx

from . import gguf

HF = "https://huggingface.co"
API = HF + "/api"

# Model cards are big (the Qwen3.5 one is 78 kB) and change rarely, so a warm
# copy is kept for a while. One lock: two threads asking for the same card
# should cost one request, not two.
_CACHE_TTL = 900.0
_cache: Dict[str, Tuple[float, Any]] = {}
_cache_lock = threading.Lock()

# trust_env=True reads the shell's *_proxy variables, and a malformed one (an empty port, say) raises at client
# construction — which would take this whole module, and every import of it, down with it. Fall back to a direct
# client rather than failing to start.
try:
    _client = httpx.Client(timeout=httpx.Timeout(20.0, read=60.0), follow_redirects=True, trust_env=True)
except Exception:
    _client = httpx.Client(timeout=httpx.Timeout(20.0, read=60.0), follow_redirects=True, trust_env=False)


def _cached(key: str, fetch) -> Any:
    """Return the cached value for `key`, else call `fetch()` and remember it."""
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < _CACHE_TTL:
            return hit[1]
    value = fetch()
    with _cache_lock:
        _cache[key] = (now, value)
    return value


# ─────────────────────────────────────────────────────────────
# Sections: what the model is FOR
# ─────────────────────────────────────────────────────────────
# Order matters: the first rule that matches wins, so the specific name checks
# come before the broad pipeline_tag ones (a translation model is also tagged
# text-generation, and a vision model is also an image-text-to-text).
SECTIONS: List[Dict[str, str]] = [
    {"id": "chat", "label": "Writing & chat", "hint": "Proofreading, highlights, video ideas, effect recipes."},
    {"id": "translate", "label": "Translation", "hint": "Turns captions from one language into another."},
    {"id": "vision", "label": "Vision", "hint": "Reads frames: what is on screen, scene and mood."},
    {"id": "image", "label": "Images", "hint": "Draws pictures from a description."},
    {"id": "music", "label": "Music", "hint": "Makes instrumental background music."},
    {"id": "speech", "label": "Speech to text", "hint": "Turns the voice in your video into captions."},
    {"id": "other", "label": "Not supported yet", "hint": "The studio has no engine for this kind of model."},
]

SECTION_IDS = [s["id"] for s in SECTIONS]

# Which studio tasks a model in each section can serve (mirrors catalog tasks).
SECTION_TASKS: Dict[str, List[str]] = {
    "chat": ["verify", "emphasis", "ideas", "effects", "plan"],
    "translate": ["translate"],
    "vision": ["vision", "ideas", "effects", "plan"],
    "image": ["image"],
    "music": ["music"],
    "speech": ["transcribe"],
    "other": [],
}


def _pipeline(tags: List[str], pipeline_tag: str = "") -> str:
    for t in tags or []:
        if t.startswith("pipeline:"):
            return t.split(":", 1)[1]
    return pipeline_tag or ""


def classify(repo: str, tags: Optional[List[str]] = None, pipeline_tag: str = "",
             files: Optional[List[str]] = None, base_model: str = "") -> Dict[str, Any]:
    """Which studio section a model belongs to, and why.

    Search results carry tags but no file listing (the hub does not send one
    there), while a single-model lookup does. So this works from tags and the
    repository name first and only uses `files` when it has them.

    Returns {"section", "reason", "runtime", "needs", "tasks"}: `runtime` is
    the engine that would run it ("" when nothing here can) and `needs` says
    what is missing, so the browser can explain a model instead of hiding it.
    """
    name = repo.lower()
    tail = name.split("/")[-1]
    tags_l = [t.lower() for t in (tags or [])]
    pipe = _pipeline(tags_l, pipeline_tag).lower()
    names = [f.lower() for f in (files or [])]
    hay = " ".join([tail, (base_model or "").lower(), pipe, " ".join(tags_l)])

    def has(*frag: str) -> bool:
        return any(f in n for f in frag for n in names)

    has_files = bool(files)
    # A GGUF build is what llama.cpp can run. With no file list (search results)
    # the tag or the -GGUF name is the evidence.
    is_gguf = has(".gguf") if has_files else ("gguf" in tags_l or tail.endswith("-gguf"))
    is_moe = _is_moe(tail)

    def out(section: str, reason: str, runtime: str = "", needs: str = "") -> Dict[str, Any]:
        return {"section": section, "reason": reason, "runtime": runtime, "needs": needs,
                "tasks": SECTION_TASKS[section], "moe": is_moe}

    # ── speech to text ──
    if "whisper" in hay or "faster-whisper" in hay or pipe == "automatic-speech-recognition":
        if pipe == "automatic-speech-recognition" and has_files and not has("model.bin"):
            return out("speech", "Speech-to-text model, but not in the CTranslate2 layout the studio loads.",
                       needs="Use a whisper-*-ct2 repository, or convert this one to CTranslate2.")
        if "ct2" in hay or "faster-whisper" in hay or not has_files:
            return out("speech", "Speech-to-text model.", "whisper")
        return out("speech", "Speech-to-text model.", "whisper",
                   needs="The studio loads CTranslate2 whisper folders; this one may need converting.")

    # ── music ──
    if "ace-step" in hay or "acestep" in hay:
        return out("music", "ACE-Step music model.", "acestep")
    if any(k in hay for k in ("stable-audio", "musicgen", "audioldm", "diffusion-transformer-audio")):
        return out("other", "A music model, but the studio only runs ACE-Step.",
                   needs="Pick an ACE-Step repository, or add a music provider in AI Models.")

    # ── translation ──
    if any(k in hay for k in ("hy-mt", "hymt", "translategemma", "hunyuan-mt", "tower-plus", "nllb", "opus-mt", "madlad")):
        if is_gguf or not has_files or pipe in ("text-generation", "text2text-generation", "translation", ""):
            return out("translate", "Translation model.", "llama")
        return out("translate", "Translation model, but this repository has no GGUF build.",
                   needs="Look for a -GGUF repository of the same model.")

    # ── images ──
    if any(k in hay for k in ("qwen-image", "flux", "z-image", "stable-diffusion", "sdxl", "sd3",
                              "sd-turbo", "kolors", "hunyuanimage")):
        if is_gguf:
            return out("image", "Image model in GGUF form.", "sd")
        if pipe in ("text-to-image", "image-to-image", "") or "diffusion" in hay:
            return out("other", "An image model, but this repository has no GGUF build.",
                       needs="stable-diffusion.cpp reads GGUF; look for a -GGUF repository of the same model.")
        return out("other", "Not a kind of model the studio can run.")

    # ── vision ──
    # A repository only counts as vision when its name says so, or it actually
    # ships a projector (mmproj). The hub's "image-text-to-text" tag is not
    # enough: the current Qwen models carry it even in their text-only GGUF
    # builds, and those belong in the writing section.
    vision_by_name = bool(re.search(r"[-_.]vl[-_.]?|\bvl\b|vision|llava|moondream|pixtral|internvl|minicpm-v", tail))
    if is_gguf:
        if vision_by_name:
            return out("vision", "Reads images and video frames.", "llama")
        if has("mmproj"):
            # A projector means it can also see, not that seeing is all it does:
            # the current Qwen builds are text models that happen to ship one.
            # It stays in the writing section and gains the vision task.
            return {"section": "chat", "reason": "Text model that can also read images.",
                    "runtime": "llama", "needs": "", "moe": is_moe,
                    "tasks": sorted(set(SECTION_TASKS["chat"]) | set(SECTION_TASKS["vision"]))}
        return out("chat", "Text model in GGUF form.", "llama")
    if vision_by_name or pipe in ("visual-question-answering", "video-text-to-text", "image-text-to-text"):
        return out("other", "A vision model, but this repository has no GGUF build.",
                   needs="Look for a -GGUF repository of the same model.")

    # ── plain text ──
    if is_gguf:
        return out("chat", "Text model in GGUF form.", "llama")
    if pipe in ("text-generation", "text2text-generation", "fill-mask", "conversational"):
        return out("other", "A text model, but this repository has no GGUF build.",
                   needs="llama.cpp reads GGUF; look for a -GGUF repository of the same model.")
    if pipe in ("feature-extraction", "sentence-similarity"):
        return out("other", "An embedding model; the studio has no use for one yet.")
    if pipe in ("text-to-speech", "text-to-audio"):
        return out("other", "A speech-synthesis model; the studio has no engine for it yet.")
    return out("other", "Not a kind of model the studio can run.")


# ─────────────────────────────────────────────────────────────
# Families and versions
# ─────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Family:
    """One model family and the generations it has been through, oldest first.

    `generations` is the release ladder and is what answers "is something newer
    out?". Two things deliberately are *not* part of it:

      sizes   Qwen3.5-9B is a bigger sibling of Qwen3.5-4B, not its successor, so
              having one size never means another is "newer" than what you have.
      MoE     Qwen3.6-35B-A3B is a different shape on its own ladder, found by
              `active_re`, and is never offered as an upgrade for a dense model.

    `version_re` and `size_re` are applied to the repository's last name segment
    and each capture one group. They exist so `family_of` stays one uniform
    function instead of a pile of per-family special cases: a new family is one
    more line in `FAMILIES`, not new code.

    The ladder is a claim about the past, not about the future. When a publisher
    ships a generation nobody here has heard of, `discover()` finds it on the hub
    and the app says so rather than calling a fresh model "current".
    """
    key: str
    pattern: str
    generations: Tuple[str, ...]
    note: str = ""
    sizes: Tuple[str, ...] = ()
    version_re: str = ""
    size_re: str = ""
    active_re: str = ""
    publisher: str = ""      # the account that publishes the official weights


# ── Reading a version out of a repository name ──
# This is the whole difficulty of telling generations apart, and the reason it
# cannot be a loose digit search. A repository name is full of numbers that are
# not versions:
#
#     Qwen-Image-2512        a date (December 2025), not release 2512
#     ACE-Step-5Hz-LM        a sampling rate, not release 5
#     Hy-MT-1.8B             1.8 is the parameter count, not the version
#     SmolLM-135M            135 is the parameter count
#
# Three shapes of "not a version" have to be rejected, so there are three
# patterns. Each is written with the mistake it prevents in a comment.
#
# A size glued straight onto the digits ("4B" in "gemma-4-e4b", "135M" in
# "SmolLM-135M") means the number was never a version. Note the lookahead allows
# any further digits first: without that, "135M" would match "13" and stop.
_NOT_SIZE = r"(?!\d*[._-]?[bm])"
# Loose: used where a hyphen always separates the version from a following
# number, so a glued size is the only thing to rule out. This is what keeps
# "Qwen3-30B-A3B" reading as version 3 with a 30B size.
_VER = r"(\d+(?:\.\d+)?)" + _NOT_SIZE
# Strict: nothing at all may follow the number, which is how "5Hz" is refused.
_VER_STRICT = r"(\d+(?:\.\d+)?)(?![a-z0-9])"
# Short: one digit and at most one decimal. Versions in these families are 1, 2
# and 2.1, so the four-digit date stamps are out of range by construction.
_VER_SHORT = r"(\d(?:\.\d)?)(?![0-9])"
# A parameter count: `4B`, `0.8B`, `235b`, `350m`, `1_5B`, `E4B` (Gemma's
# "effective parameters"). The lookbehind keeps `4B` from matching inside `14B`.
_SIZE = r"(?<![A-Za-z0-9.])(e?)(\d+(?:[._]\d+)?)([BMbm])(?![A-Za-z0-9])"
# A mixture-of-experts activation count: the `A3B` in `35B-A3B`.
_ACTIVE = r"(?i)(?:^|[-_.])a(\d+(?:\.\d+)?)b(?![a-z0-9])"

# The Qwen line, which moved three generations in the first half of 2026:
# 2.5 -> 3 -> 3.5 -> 3.6 -> 3.8. There is no open-weights 3.7 (it existed only as
# a hosted API model), and 3.8 shipped two very different shapes — a 27B dense
# model and a 180B MoE experimental preview of the Qwen4 architecture.
_QWEN_GENERATIONS = ("2.5", "3", "3.5", "3.6", "3.8")

FAMILIES: Tuple[Family, ...] = (
    Family("qwen", r"\bqwen(?![-_.]?image)", _QWEN_GENERATIONS,
           "Qwen is on its fourth generation: 3.5, then 3.6, then 3.8. There is no open 3.7.",
           ("0.8b", "2b", "4b", "9b", "27b", "35b-a3b", "122b-a10b", "397b-a17b"),
           # A lookbehind rather than \b: publishers that prefix a family with the
           # model owner ("bartowski/Qwen_Qwen3.5-4B-GGUF") put an underscore
           # right before the name, and \b would refuse to match there.
           version_re=r"(?<![a-z0-9])qwen[._]?" + _VER,
           size_re=_SIZE, active_re=_ACTIVE, publisher="Qwen"),
    Family("lfm", r"\blfm[._-]?\d", ("2", "2.5", "3"), "Liquid AI LFM3 is the current LFM (LFM2.5 is the one before it).",
           ("230m", "350m", "700m", "1.2b", "1.7b", "2b", "2.6b", "8b-a1b"),
           version_re=r"\blfm[._-]?" + _VER, size_re=_SIZE, active_re=_ACTIVE),
    Family("gemma", r"\bgemma[._-]?\d", ("1", "2", "3", "4"),
           "Gemma 4 is the current Gemma line, and every size in it reads images.",
           ("270m", "1b", "2b", "e2b", "e4b", "4b", "12b", "26b", "31b"),
           version_re=r"(?<![a-z0-9])gemma[._-]?" + _VER, size_re=_SIZE, active_re=_ACTIVE),
    Family("hymt", r"\bhy[._-]?mt\d?", ("1", "2"), "Hy-MT2 is Tencent's current translation model.",
           ("0.6b", "1.8b", "7b", "30b-a3b"), version_re=r"\bhy[._-]?mt" + _VER, size_re=_SIZE),
    Family("whisper", r"\bwhisper", (), "OpenAI Whisper: the sizes are the generations, newest last.",
           (), version_re=r"\bwhisper"),
    Family("acestep", r"\bace[._-]?step", ("1.5",), "ACE-Step 1.5 is the newest ACE-Step.",
           version_re=r"\bace[._-]?step[._-]?" + _VER_STRICT),
    Family("qwenimage", r"\bqwen[._-]?image", ("1", "2", "2.1"), "Qwen-Image.",
           version_re=r"\bqwen[._-]?image[._-]?" + _VER_SHORT),
    Family("flux2", r"\bflux[._-]?2", ("2",), "FLUX.2 image models.",
           version_re=r"\bflux[._-]?" + _VER_SHORT),
    Family("zimage", r"\bz[._-]?image", ("1",), "Z-Image.",
           version_re=r"\bz[._-]?image[._-]?" + _VER_SHORT),
    Family("granite", r"\bgranite", ("3.0", "3.1", "3.2", "3.3", "4.0", "4.1", "4.2"),
           "IBM Granite. Enterprise-safe licence and very strong at structured output.",
           ("258m", "350m", "1b", "2b", "3b", "7b", "8b", "30b"),
           version_re=r"(?<![a-z0-9])granite(?:-vision)?[._-]?" + _VER,
           size_re=_SIZE, active_re=_ACTIVE),
    Family("smollm", r"\bsmollm", ("1", "2", "3"), "Hugging Face SmolLM: tiny English-first models.",
           ("135m", "360m", "1.7b", "3b"),
           version_re=r"(?<![a-z0-9])smollm[._-]?" + _VER, size_re=_SIZE),
)

# Specialist branches of a family, which are not superseded when the chat line
# moves on. `Qwen3-ASR` is still current speech-to-text even though the chat
# generation is 3.8, and telling the user to replace a working ASR model with a
# chat model would be worse than saying nothing. Matched on the repository name.
_SPECIALIST_RE = re.compile(r"(?<![a-z])(asr|tts|forcedaligner|aligner|embedding|embed|"
                            r"rerank|ocr|guard|vpr|omni)(?![a-z])", re.I)


def is_specialist(repo: str) -> bool:
    """Is this a specialist model (speech, embeddings, OCR) rather than a chat one?"""
    return bool(_SPECIALIST_RE.search(repo.split("/")[-1]))

_BY_KEY: Dict[str, Family] = {f.key: f for f in FAMILIES}


def _num(text: str) -> float:
    """'3.5' -> 3.5, 'v3' -> 3.0, so versions can be ordered numerically."""
    try:
        return float(text.lstrip("vV"))
    except (TypeError, ValueError):
        return -1.0


def _sort_versions(values: Tuple[str, ...] | List[str]) -> List[str]:
    """Oldest first. `lastModified` cannot do this job: a 3.5 repository is often
    touched after the 3.6 one it predates, so the order has to come from the
    ladder itself.

    '4' and '4.0' are one release written two ways, and the hub really does use
    both for the same family. Left alone, a model on one of them is told the
    other is a newer generation and offered a pointless upgrade. Only numbers are
    compared this way: Whisper's ladder is sizes, not versions, and every one of
    them is unorderable as a number.
    """
    seen_num: set = set()
    seen_text: set = set()
    out: List[str] = []
    for v in sorted(values, key=_num):
        key = _num(v)
        if key >= 0:
            if key in seen_num:
                continue
            seen_num.add(key)
        elif v in seen_text:
            continue
        else:
            seen_text.add(v)
        out.append(v)
    return out


# ─────────────────────────────────────────────────────────────
# Learned ladders: generations this code did not ship with
# ─────────────────────────────────────────────────────────────
# FAMILIES says what was true when it was written. The hub says what is true
# now. These two are merged (never overwriting a known generation, so a typo in
# a repository name cannot invent a fake release) and cached in memory for the
# life of the process.
_learned: Dict[str, List[str]] = {}


def learn(family: str, version: str) -> None:
    """Record a generation the hub has but the ladder did not.

    Guarded, because this reads numbers out of repository names and any leftover
    mistake here would invent a release that never happened: a learned version
    must look like a release number, not a date, a size or a sampling rate. The
    ladder in `FAMILIES` is never overwritten, so a mistake can only fail to be
    learned, never corrupt what is already known.
    """
    fam = _BY_KEY.get(family)
    if not fam or not version or version in fam.generations:
        return
    if not _plausible_version(version):
        return
    _learned[fam.key] = _sort_versions(list(fam.generations) + [version])


def _plausible_version(version: str) -> bool:
    """Could this be a release number? Only versions learned from the hub are checked."""
    return bool(re.match(r"^\d{1,3}(\.\d{1,2})?$", version)) and float(version) <= 99.0


def ladder(family: str) -> List[str]:
    """A family's release ladder, oldest first, including anything learned live."""
    fam = _BY_KEY.get(family)
    if not fam:
        return []
    known = list(WHISPER_LADDER) if family == "whisper" else list(fam.generations)
    return _sort_versions(known + _learned.get(family, []))


# Whisper has no numeric versions: the sizes *are* the ladder, and `large-v3` and
# `large-v3-turbo` are the same generation. Kept explicit so the ordering of
# "tiny, base, small, medium, large" is stated once, here.
WHISPER_LADDER = ("tiny", "base", "small", "medium", "large-v3", "large-v3-turbo")

def _size_key(text: str) -> float:
    """'4b' -> 4.0, '230m' -> 0.23, '35b-a3b' -> 35.0; unorderable sorts last."""
    m = re.match(r"^(\d+\.?\d*)\s*([bm])", (text or "").strip().lower())
    if not m:
        return 1e9
    return float(m.group(1)) * (0.001 if m.group(2) == "m" else 1.0)


def _active_b(tail: str) -> float:
    """The active parameter count of a MoE model: `35B-A3B` -> 3.0."""
    m = re.search(_ACTIVE, tail)
    return float(m.group(1).replace("_", ".")) if m else 0.0


def _is_moe(text: str) -> bool:
    """Is this the mixture-of-experts variant? (Qwen3.6-35B-A3B)"""
    return bool(re.search(_ACTIVE, text))


def family_of(repo: str) -> Optional[Dict[str, Any]]:
    """Split a repository name into family, generation and size, or None.

    "unsloth/Qwen3.5-4B-GGUF" -> {"key": "qwen", "generation": "3.5",
                                  "size": "4b", "active_b": 0.0, "moe": False, ...}
    """
    tail = repo.split("/")[-1].lower()
    for fam in FAMILIES:
        if not re.search(fam.pattern, tail):
            continue
        if fam.key == "whisper":
            return _whisper(fam, tail)
        version = ""
        if fam.version_re:
            m = re.search(fam.version_re, tail, re.I)
            if m:
                version = m.group(1).lower().lstrip("v") if m.groups() and m.group(1) else ""
        if not version:
            # A family name with no version in it (an "ACE-Step music model"
            # search hit): assume the line people mean now rather than guessing.
            version = fam.generations[-1] if fam.generations else ""
        size = ""
        if fam.size_re:
            m = re.search(fam.size_re, tail, re.I)
            if m:
                size = f"{m.group(1).lower()}{m.group(2).replace('_', '.')}{m.group(3).lower()}"
        active = _active_b(tail)
        return {"key": fam.key, "generation": version, "size": size,
                "active_b": active, "moe": active > 0,
                "ladder": ladder(fam.key), "sizes": list(fam.sizes), "note": fam.note}
    return None


def _whisper(fam: Family, tail: str) -> Dict[str, Any]:
    """Whisper's generation is its size.

    `large-v3` and `large-v3-turbo` really are two different models (turbo is a
    distilled encoder, not a re-quantization), and turbo is the one a subtitle
    editor wants, so turbo sits at the top of the ladder.
    """
    size = "large-v3-turbo" if "turbo" in tail else ""
    if not size:
        for name in WHISPER_LADDER:
            if re.search(rf"(?<![a-z0-9]){name.replace('-', '[._-]?')}(?![a-z0-9])", tail):
                size = name
                break
    size = size or WHISPER_LADDER[-1]
    return {"key": fam.key, "generation": size, "size": size, "active_b": 0.0,
            "moe": False, "ladder": list(WHISPER_LADDER), "sizes": list(WHISPER_LADDER),
            "note": fam.note}


def version_status(repo: str, live: bool = False) -> Dict[str, Any]:
    """Is this the newest generation of its family, and what came after it?

    Sizes are deliberately not part of "newer": having Qwen3.5-4B is not fixed by
    Qwen3.5-9B, only by a later generation. Specialist models (speech, OCR,
    embeddings) are never reported as outdated, because a newer chat generation
    does not replace them.

    With `live` the ladder is first refreshed against the hub, so a generation
    released after this file was written shows up as newer instead of being
    silently accepted.
    """
    if is_specialist(repo):
        return {"known": False, "specialist": True}
    if live:
        refresh_ladders()
    fam = family_of(repo)
    if not fam:
        return {"known": False}
    gens, here = fam["ladder"], fam["generation"]
    idx = gens.index(here) if here in gens else len(gens) - 1
    newer = gens[idx + 1:]
    return {"known": True, "family": fam["key"], "generation": here, "note": fam["note"],
            "latest": gens[-1] if gens else here, "is_latest": not newer, "newer": newer,
            "unlisted": here not in gens}


def siblings(repo: str, gguf_only: bool = True, limit: int = 40) -> Dict[str, Any]:
    """Other models of the same family and generation: the size ladder.

    For Qwen3.5-4B this lists 0.8B/2B/9B/27B, and the MoE line separately.

    Searching for the bare family name does not work: "qwen" returns the most
    downloaded forty repositories in the whole line, which the newest generation
    fills, and the generation being asked about never appears. So two queries are
    made — the family alone for the full history, and the family with the exact
    generation for the ladder itself — and the results merged.
    """
    fam = family_of(repo)
    if not fam:
        return {"family": "", "generation": "", "sizes": [], "moe": []}
    queries = [f"{fam['key']} {fam['generation']}", fam["key"]]
    seen: Dict[str, Dict[str, Any]] = {}
    for query in queries:
        for m in _search_api(query, limit=max(limit, 40)):
            other = family_of(m["id"])
            if not other or other["key"] != fam["key"] or other["generation"] != fam["generation"]:
                continue
            if gguf_only and not _is_gguf(m):
                continue
            if m["id"] not in seen:
                seen[m["id"]] = {**_row(m), "size": other["size"], "moe": other["moe"]}
    # Someone's own conversion or fine-tune of the same size is not a sibling worth
    # offering next to the official one. They are still shown (a person may want
    # one) but only after every official build of that size, and never as the
    # first thing under a size heading.
    def official(row: Dict[str, Any]) -> int:
        return 1 if (is_finetune(row["id"]) or publish_rank(row["id"])) else 0

    sizes, moe = [], []
    for row in seen.values():
        (moe if row.pop("moe") else sizes).append(row)
    sizes.sort(key=lambda r: (_size_key(r.get("size", "")), official(r), -r["downloads"]))
    moe.sort(key=lambda r: (_size_key(r.get("size", "")), official(r), -r["downloads"]))
    return {"family": fam["key"], "generation": fam["generation"], "sizes": sizes, "moe": moe}


def search_versions(family: str, gguf_only: bool = True, limit: int = 40) -> List[Dict[str, Any]]:
    """Every repository of one family, GGUF builds first."""
    rows = _search_api(family, limit=limit)
    out = []
    for m in rows:
        fam = family_of(m["id"])
        if not fam or fam["key"] != family:
            continue
        if gguf_only and not _is_gguf(m):
            continue
        out.append(_row(m))
    out.sort(key=lambda r: (not r.get("gguf"), r["id"]))
    return out


def refresh_ladders(families: Optional[List[str]] = None) -> Dict[str, List[str]]:
    """Ask the hub which generations of each family exist, and remember the new ones.

    This is the answer to "my list says 3.5 is current, but is it?". The ladder
    in `FAMILIES` is only used for *ordering*; the newest generation is always
    taken from the hub, so a release this file never heard of is caught instead
    of being reported as current.

    One search per family, run in parallel because they are independent and the
    hub is slow. Cached like everything else here, and a family that cannot be
    reached is simply left as it was: a network problem must never make the app
    claim a model is out of date.
    """
    wanted = families or [f.key for f in FAMILIES if f.generations]
    return _cached("ladders:" + ",".join(sorted(wanted)), lambda: _refresh_all(wanted))


def _refresh_all(keys: List[str]) -> Dict[str, List[str]]:
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(keys)))) as pool:
        found = list(pool.map(_refresh_one, keys))
    return dict(zip(keys, found))


def _refresh_one(key: str) -> List[str]:
    """Every generation of one family that the hub currently serves."""
    fam = _BY_KEY.get(key)
    if not fam or not fam.version_re:
        return ladder(key)
    seen = set()
    for row in _search_api(key, limit=60):
        tail = (row.get("id") or "").split("/")[-1].lower()
        m = re.search(fam.version_re, tail, re.I)
        if m and m.group(1):
            seen.add(m.group(1).lower().lstrip("v"))
    known = set(ladder(key))
    for version in seen - known:
        learn(key, version)
    return ladder(key)


# ─────────────────────────────────────────────────────────────
# Abilities: what a model can actually DO
# ─────────────────────────────────────────────────────────────
# "Which section" is not enough. A 27B model that reads video, a 4B model that is
# text-only, and a 3B translator all live in the chat section, and the studio
# treats them very differently: one can describe a frame, another cannot.
#
# The trustworthy source is `config.json`, not the repository name. From Qwen3.5
# onwards the vision tower is part of the model itself and there is no `-VL` in
# the name at all, so "the name says VL" is no longer a usable test. The config
# says outright whether a `vision_config` exists.
#
# Two signals are combined, because neither alone is complete:
#
#   config.json     the truth about the architecture: vision tower, expert count,
#                   context length, parameter count
#   the file list   whether a usable GGUF projector ships in this repository
#                   (a model can be vision-capable and still not runnable here
#                   until its mmproj is downloaded)

# Config keys that hold the real context window, in the order transformers uses.
_CTX_KEYS = ("max_position_embeddings", "n_positions", "seq_length", "max_sequence_length",
             "sliding_window", "max_seq_len")

# Architectures that mean "this model reads images", from the model's own
# architecture string. Used only when config.json could not be read.
_VISION_ARCHS = ("conditionalgeneration", "vision", "vl", "omni", "llava", "minicpmv", "internvl")

# Architectures that mean "this model listens", for the audio/ASR question.
_AUDIO_ARCHS = ("omni", "asr", "qwen3a", "voxtral", "ultravox", "audio")


def _config(repo: str) -> Dict[str, Any]:
    """`config.json` for a repository, or {} when it is missing or unreadable.

    A GGUF repository has no `config.json`: it holds quantized weights, not the
    original model. Those cards do say which model they were made from
    (`base_model: Qwen/Qwen3.5-4B`), so that repository is asked instead. Without
    this the browser could say nothing about a GGUF model's context length or
    vision tower, which is exactly the information it is there to show.
    """
    def fetch() -> Dict[str, Any]:
        for candidate in _config_sources(repo):
            try:
                r = _client.get(f"{HF}/{candidate}/raw/main/config.json")
                if r.status_code == 200 and isinstance(r.json(), dict):
                    return r.json()
            except Exception:
                continue
        return {}
    return _cached(f"config:{repo}", fetch)


def _config_sources(repo: str) -> List[str]:
    """Which repositories to try for a config, most direct first."""
    out = [repo]
    try:
        r = _client.get(f"{API}/models/{repo}")
        if r.status_code == 200:
            base = (r.json().get("cardData") or {}).get("base_model")
            if isinstance(base, list):
                base = base[0] if base else ""
            if isinstance(base, str) and base.count("/") == 1 and base != repo:
                out.append(base)
    except Exception:
        pass
    return out


def _has_own_config(repo: str) -> bool:
    """Does this repository carry a config.json, or is it a quantized build of another?"""
    return _has_file(repo, ("config.json",))


def _has_file(repo: str, names: Tuple[str, ...]) -> bool:
    """Is any of these files at the root of a repository? Cached per repo."""
    def fetch() -> bool:
        try:
            r = _client.get(f"{API}/models/{repo}/tree/main")
            if r.status_code != 200:
                return False
            present = {f.get("path") for f in r.json() if f.get("type") == "file"}
            return any(n in present for n in names)
        except Exception:
            return False
    return _cached(f"tree:{repo}", fetch)


def _int_of(value: Any) -> int:
    return value if isinstance(value, int) and value > 0 else 0


def abilities(repo: str, files: Optional[List[str]] = None, tags: Optional[List[str]] = None,
              pipeline_tag: str = "") -> Dict[str, Any]:
    """What this model can do, read from its own configuration.

    Returns the plain facts plus a short `list` of phrases for the browser:

        {"vision": True, "video": True, "audio": False, "moe": False,
         "active_b": 3.0, "params_b": 36.0, "context": 262144, "arch": "…",
         "list": ["Reads images and video", "Mixture of experts: 3B active of 36B"], ...}

    Nothing here is guessed from the name except as a last resort, and every
    fallback is recorded in `based_on` so the UI can say where a claim came from.
    """
    cfg = _config(repo)
    source = repo if _has_own_config(repo) else (_config_sources(repo)[-1] if cfg else "")
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    arch = ((cfg.get("architectures") or [None])[0] or "").lower()
    model_type = str(cfg.get("model_type") or "").lower()
    names = [f.lower().rsplit("/", 1)[-1] for f in (files or [])]

    # Vision: the config's own `vision_config` is the authority. The projector is
    # what makes it usable *here*, and is reported separately.
    has_vision = isinstance(cfg.get("vision_config"), dict)
    based = "config" if source == repo else ("base_model" if source else "name")
    if not cfg:
        based = "name"
        has_vision = any(a in arch or a in model_type for a in _VISION_ARCHS)
        if not has_vision:
            has_vision = any(f.startswith("mmproj") for f in names)
    projector = next((f for f in names if f.startswith("mmproj")), "")

    # Video: a video preprocessor means the model was trained on video, not just
    # stills. Every Qwen3.5+ ships one, and it lives in the original repository,
    # not in the quantized build, so the check follows the base model too.
    video = any("video" in f for f in names)
    if not video and source:
        video = _has_file(source, ("video_preprocessor_config.json", "video_config.json"))
    if not video and cfg:
        video = bool(cfg.get("video_config"))

    audio = any(a in arch or a in model_type for a in _AUDIO_ARCHS)
    if not audio and files is not None:
        audio = any("audio" in f or "asr" in f for f in names)

    # Mixture of experts: how many experts, and how many run per token. This is
    # what decides whether a model is usable from RAM, so it is worth reading.
    experts = _int_of(text.get("num_experts")) or _int_of(cfg.get("num_experts"))
    per_tok = (_int_of(text.get("num_experts_per_tok")) or _int_of(cfg.get("num_experts_per_tok")))
    moe = experts > 0

    context = 0
    for key in _CTX_KEYS:
        context = _int_of(text.get(key))
        if context:
            break

    params = _param_count(source or repo)
    # Active parameters are only ever read from the model's own name ("35B-A3B"
    # is how Qwen and Liquid state it). Deriving them from the expert width needs
    # the full parameter split, which the hub does not publish; an invented figure
    # would be worse than none, since this number decides whether a model is
    # usable from RAM at all.
    active_b = _active_b(repo.split("/")[-1])

    rows: List[str] = []
    if has_vision:
        rows.append("Reads images" + (" and video" if video else ""))
    if audio:
        rows.append("Listens to audio")
    if moe and per_tok:
        rows.append(f"Mixture of experts: {per_tok} of {experts} experts run per word")
    elif moe:
        rows.append(f"Mixture of experts: {experts} experts")
    if params:
        rows.append(f"{params:.1f}B parameters")
    if active_b and moe:
        rows.append(f"Only {active_b:g}B of them active")
    if context >= 1000:
        rows.append(f"{context // 1000}k token context")
    if projector:
        rows.append("Ships the projector it needs to see")

    return {
        "vision": has_vision, "video": video, "audio": audio, "moe": moe,
        "experts": experts, "experts_per_token": per_tok,
        "active_b": active_b, "params_b": params, "context": context,
        "arch": (cfg.get("architectures") or [""])[0] if cfg else "",
        "model_type": cfg.get("model_type", "") if cfg else "",
        "projector": projector, "based_on": based, "source": source or repo, "list": rows,
    }


def _param_count(repo: str) -> float:
    """Total parameters in billions, from the safetensors index the hub reports.

    The file list already carries sizes, so this costs no extra request. A GGUF
    build is the model plus a projector, and the projector is excluded by name.

    The walk falls through to `base_model` when a repository holds no weights at
    all. Some quantized builds (the Qwen3.5-35B-A3B one among them) copy the
    original `config.json` into the repository, so a test for that file says
    "original model" when it is not: there are safetensors nowhere in the tree,
    and counting them there returns 0 rather than the real 36B.
    """
    def fetch() -> float:
        for candidate in _config_sources(repo):
            try:
                r = _client.get(f"{API}/models/{candidate}", params={"blobs": "true"})
                total = 0
                for s in r.json().get("siblings") or []:
                    name = (s.get("rfilename") or "").lower()
                    size = s.get("size") or 0
                    if not size or not name.endswith((".safetensors", ".bin")):
                        continue
                    if name.endswith(".index.json") or "vision" in name or "mmproj" in name:
                        continue
                    total += size
                if total:
                    return round(total / 2e9, 1)
            except Exception:
                continue
        return 0.0
    return _cached(f"params:{repo}", fetch)


# Publishers whose quantized builds are the ones llama.cpp is tested against.
# Used to rank two builds of the same model, not to hide anyone: a community
# conversion is still offered, just after the official one.
TRUSTED_PUBLISHERS = ("ggml-org", "unsloth", "bartowski", "lmstudio-community",
                      "mradermacher", "TheBloke", "city96", "leejet", "Comfy-Org")

# Names that mark a repository as someone's personal build rather than a release
# of the model: a distill, an uncensored fork, a prompt-tunes experiment. None of
# these is ever offered as "a newer version of what you have", because the point
# of that button is to move someone to the official current model.
FINETUNE_MARKERS = ("distill", "uncensored", "abliterated", "abliteration", "heretic",
                    "neomax", "neo-max", "imatix", "imatrix-only", "ft-", "-ft",
                    "mergekit", "tuned", "relay", "rp-", "roleplay", "abliterated")


def is_finetune(repo: str) -> bool:
    """Is this a person's own build of someone else's model?"""
    tail = repo.split("/")[-1].lower()
    return any(marker in tail for marker in FINETUNE_MARKERS)


def publish_rank(repo: str) -> int:
    """0 for a publisher we trust, 1 otherwise."""
    author = repo.split("/")[0].lower()
    return 0 if author in TRUSTED_PUBLISHERS else 1


def curated_repo(entry: Dict[str, Any]) -> str:
    """The Hugging Face repository a curated catalog entry was downloaded from.

    A curated entry is keyed by a short studio id (`qwen3-4b-instruct`), which
    means nothing on the hub, so the repository is read back out of the download
    URL every file already carries. Deriving it here means there is only ever one
    copy of the repository name in the codebase to go stale.
    """
    for spec in entry.get("files", []):
        m = re.match(r"https://huggingface\.co/([^/]+/[^/]+)/resolve/", spec.get("url", ""))
        if m:
            return m.group(1)
    return entry.get("source") or entry.get("id", "")


# ─────────────────────────────────────────────────────────────
# The Hub API
# ─────────────────────────────────────────────────────────────
def _is_gguf(m: Dict[str, Any]) -> bool:
    return "gguf" in (m.get("tags") or []) or m["id"].lower().endswith("-gguf")


def _row(m: Dict[str, Any]) -> Dict[str, Any]:
    """One model as the browser list needs it."""
    repo = m["id"]
    cls = classify(repo, tags=m.get("tags"), pipeline_tag=m.get("pipeline_tag", ""),
                   files=m.get("siblings_names") or [], base_model="")
    fam = family_of(repo) or {}
    return {
        "id": repo, "name": repo.split("/")[-1], "author": repo.split("/")[0],
        "downloads": m.get("downloads", 0), "likes": m.get("likes", 0),
        "updated": (m.get("lastModified") or "")[:10],
        "section": cls["section"], "reason": cls["reason"], "runtime": cls["runtime"],
        "tasks": cls["tasks"], "gguf": _is_gguf(m),
        "family": fam.get("key", ""), "generation": fam.get("generation", ""),
        "size": fam.get("size", ""), "moe": bool(fam.get("moe")),
        "active_b": fam.get("active_b") or 0.0,
        "gated": bool(m.get("gated")),
        "exists": True,          # confirmed or refuted by `_verify_rows`
    }


def _verify_rows(rows: List[Dict[str, Any]], limit: int = 24) -> List[Dict[str, Any]]:
    """Drop the rows whose repository the hub no longer serves, and confirm the rest.

    The search index keeps returning repositories that have been deleted or
    renamed, with their old download counts intact. `bartowski/Qwen3.5-4B-GGUF`
    still ranks near the top of "Qwen3.5 GGUF" with 242k downloads, and does not
    exist; the real one is `bartowski/Qwen_Qwen3.5-4B-GGUF`. Clicking the dead
    name gives a 401 on download with nothing the user can do about it.

    Checked for the rows actually on screen, in parallel, and only when the search
    had to hit the network — a cached page is already verified.
    """
    def check(row: Dict[str, Any]) -> str:
        return canonical_repo(row["id"])

    pool_rows = rows[:limit]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row, real in zip(pool_rows, pool.map(check, pool_rows)):
            row["exists"] = bool(real)
            if real and real != row["id"]:
                row["id"] = real                     # the hub's own spelling
    return [r for r in rows if r.get("exists", True)]


def _search_api(query: str, limit: int = 25, author: str = "", sort: str = "downloads") -> List[Dict[str, Any]]:
    params: Dict[str, Any] = {"limit": limit, "sort": sort, "direction": -1, "blobs": "true"}
    if query:
        params["search"] = query
    if author:
        params["author"] = author
    try:
        r = _client.get(API + "/models", params=params)
        r.raise_for_status()
        data = r.json()
        return data if isinstance(data, list) else []
    except Exception:
        return []


def search(query: str, limit: int = 25, section: str = "", author: str = "",
           gguf_only: bool = False, sort: str = "downloads") -> Dict[str, Any]:
    """Search the hub and annotate every hit with its section and family.

    When `section` is given the query is run with that section's own keywords
    first (searching for "GGUF" alone buries the good models), then filtered.
    Dead repositories are dropped and the survivors carry the hub's own spelling.
    """
    cache_key = f"search:{query}:{limit}:{section}:{author}:{gguf_only}:{sort}"
    return _cached(cache_key, lambda: _search_uncached(query, limit, section, author, gguf_only, sort))


def clear_search_cache() -> None:
    """Forget the cached search pages, so the next one re-checks what it returns."""
    with _cache_lock:
        for key in [k for k in _cache if k.startswith("search:")]:
            _cache.pop(key, None)


def _search_uncached(query: str, limit: int, section: str, author: str,
                     gguf_only: bool, sort: str) -> Dict[str, Any]:
    q = query.strip()
    if not q and not author:
        # No query: show what each section is best known for, so the page is
        # never empty on first open.
        q = "GGUF" if section in ("", "chat") else ""
    rows = _search_api(q, limit=max(limit * 2, 40), author=author, sort=sort)
    out = [_row(m) for m in rows]
    if section:
        out = [r for r in out if r["section"] == section]
    if gguf_only:
        out = [r for r in out if r["gguf"]]
    # Repositories the studio cannot run are still worth showing, but last.
    out.sort(key=lambda r: (r["section"] == "other", -r["downloads"]))
    shown = out[:limit]
    # Only the rows about to be displayed are checked, and only after the cheap
    # filters, so this costs at most one request per visible card.
    _verify_rows(shown)
    return {"models": shown, "sections": SECTIONS, "total": len(out)}


def canonical_repo(repo: str) -> str:
    """The repository's real name, or "" if it does not exist.

    Two reasons this is not a plain boolean:

    The hub's search index keeps serving repositories that have since been
    deleted or renamed, with their old download counts intact. Offering one of
    those leads to a 401 on the first download with nothing the user can do
    about it.

    And repository names are case-insensitive on the way in — the hub answers a
    lowercase `unsloth/qwen3.5-4b-gguf` with a redirect to the correct spelling.
    Constructing a name and getting it back verbatim would put the wrong case in
    the address bar and in anything derived from it later, so the name the hub
    settled on is what gets returned.
    """
    def fetch() -> str:
        try:
            r = _client.get(f"{API}/models/{repo}")
            if r.status_code != 200:
                return ""
            path = httpx.URL(str(r.url)).path          # after the case redirect
            parts = [p for p in path.split("/") if p]
            return "/".join(parts[-2:]) if len(parts) >= 2 else repo
        except Exception:
            return ""
    return _cached(f"exists:{repo}", fetch)


def exists(repo: str) -> bool:
    """Is this repository actually there?"""
    return bool(canonical_repo(repo))


# What publishers append to a model name when they publish a quantized build,
# and what they put in front of it. Both are stripped to recover the name of the
# model itself, which is what the next generation's builds are named after.
_GGUF_SUFFIXES = ("-gguf", "-mtp", "-nvfp4", "-bnb-4bit", "-fp8", "-i1", "-awq", "-gptq",
                  "-q4_k_m", "-q5_k_m", "-q8_0", "-f16", "-bf16")
_GGUF_PREFIXES = ("qwen_", "google_", "mistralai_", "ibm-granite_", "meta-llama_", "openbmb_",
                  "opengvlab_", "microsoft_", "nvidia_", "tencent_", "liquidai_", "huggingfacetb_")


def base_name(repo: str) -> str:
    """The model's own name, with the publisher's decorations taken off.

        unsloth/Qwen3-4B-Instruct-2507-GGUF      -> Qwen3-4B-Instruct-2507
        bartowski/Qwen_Qwen3.5-4B-GGUF          -> Qwen3.5-4B
        ggml-org/Qwen3.8-27B-GGUF                -> Qwen3.8-27B
        unsloth/Qwen3.8-27B-MTP-GGUF            -> Qwen3.8-27B

    Recovering this is what makes "the same model, one generation on"
    constructible instead of guessable. Case is preserved: the result is used to
    build repository names, and `Qwen3.5-4B` is not the same string as
    `qwen3.5-4b`.
    """
    tail = repo.split("/")[-1]
    changed = True
    while changed:                       # "-mt-gguf" needs two passes
        changed = False
        low = tail.lower()
        for suffix in _GGUF_SUFFIXES:
            if low.endswith(suffix):
                tail, changed = tail[: -len(suffix)], True
                break
    for prefix in _GGUF_PREFIXES:
        if tail.lower().startswith(prefix):
            tail = tail[len(prefix):]
            break
    return tail.strip("-_")


def rewrite_version(name: str, family: str, version: str) -> str:
    """The same model's name with its generation replaced: Qwen3-4B -> Qwen3.5-4B.

    This is why `Family.version_re` captures the version as its own group: the
    match tells us exactly which characters to swap. A family whose pattern has no
    version group (Whisper names its generations in words) returns "" rather than
    guessing.
    """
    fam = _BY_KEY.get(family)
    if not fam or not fam.version_re or not version:
        return ""
    m = re.search(fam.version_re, name, re.I)
    if not m or m.re.groups < 1:
        return ""
    return name[: m.start(1)] + version + name[m.end(1):]


def gguf_repos(name: str, family: str) -> List[str]:
    """Where the quantized builds of a model live, most trusted first.

    Constructed, not searched for. The hub is full of a user's own conversion of
    a model someone else fine-tuned, and ranking those by download count is how a
    "newer version" button ends up pointing at `somebody/Qwen3.8-4B-Distill-…`.
    The official converters follow fixed naming conventions, so the right
    repository can simply be written down and then checked with `exists()`.
    """
    fam = _BY_KEY.get(family)
    owner = (fam.publisher if fam and fam.publisher else name.split("-")[0]).lower()
    out = [f"unsloth/{name}-GGUF", f"ggml-org/{name}-GGUF",
           f"lmstudio-community/{name}-GGUF", f"bartowski/{owner}_{name}-GGUF",
           f"{name}-GGUF"]
    seen: set = set()
    return [r for r in out if not (r in seen or seen.add(r))]


# Release tags that describe *this* build rather than the model, and that do not
# survive into the next generation:
#     Qwen3-4B-Instruct-2507  -> the 3.5 successor is plain Qwen3.5-4B
#     Qwen3-VL-4B-Instruct   -> Qwen3.5 merged vision in, so it is Qwen3.5-4B
# Keeping one of these would construct a repository nobody has ever published.
_RELEASE_TAGS = ("instruct-2507", "instruct-2512", "instruct-2410", "instruct", "thinking",
                 "base", "vl", "it", "chat")


def _strip_release_tags(name: str) -> str:
    """The model's name without the tag that describes one particular release."""
    changed = True
    while changed:
        changed = False
        low = name.lower()
        for tag in _RELEASE_TAGS:
            if low.endswith("-" + tag):
                name = name[: -(len(tag) + 1)]
                changed = True
                break
    return name


def _name_variants(base: str, family: str, generation: str) -> List[str]:
    """Every name the next generation of this model might have been published under.

    Publishers are not consistent about what travels with a model's name:

        gemma-3-4b-it            -> gemma-4-4b-it        (the tag stays)
        Qwen3-4B-Instruct-2507   -> Qwen3.5-4B           (the tag goes)
        Qwen3-VL-4B-Instruct     -> Qwen3.5-4B           (and so does `-VL`)
        unsloth/gemma-4-12b-it   -> ggml-org/gemma-4-12B-it   (even the case differs)

    So each plausible spelling is generated and checked. Bounded, because each
    check is a request to the hub.
    """
    out: List[str] = []

    def add(name: str) -> None:
        if name and name not in out and len(out) < 6:
            out.append(name)

    def rewrite_all(name: str) -> None:
        add(rewrite_version(name, family, generation))

    rewrite_all(base)
    stem = _strip_release_tags(base)
    # Qwen3.5 folded vision into the base model, so the `-VL` of an older name has
    # no successor: `Qwen3-VL-8B` became `Qwen3.5-9B`, not `Qwen3.5-VL-8B`.
    for without_vl in {stem.replace("-VL-", "-"), re.sub(r"(?i)[-_.]vl[-_.]", "-", stem)}:
        rewrite_all(without_vl)
        for tag in ("it", "Instruct", "Instruct-2507"):     # the tags publishers keep
            add(f"{rewrite_version(without_vl, family, generation)}-{tag}")
    # Some publishers write the size in lower case (`gemma-4-12b-it`).
    for size_re in (r"(?<=\d)[bB](?=-|$)",):
        alt = re.sub(size_re, lambda m: m.group(0).lower(), base)
        if alt != base:
            rewrite_all(alt)
    return out


def upgrade_repo(repo: str, generation: str) -> Optional[Dict[str, Any]]:
    """The quantized build of this same model, one generation on, if one exists.

    Returns None rather than a guess when the line has no build at that size —
    which is the common and honest case: the 3.8 line has no 4B, so a 4B user is
    told there is nothing at their size instead of being handed a 27B.
    """
    fam = family_of(repo)
    if not fam:
        return None
    base = base_name(repo)
    for name in _name_variants(base, fam["key"], generation):
        for candidate in gguf_repos(name, fam["key"]):
            real = canonical_repo(candidate)
            if real:
                other = family_of(real) or {}
                return {"repo": real, "generation": generation,
                        "size": other.get("size", "") or fam.get("size", ""),
                        "size_match": "same", "same_size": other.get("size") == fam.get("size"),
                        "source": "official"}
    return None


def model_info(repo: str, disk_free_gb: float = 0.0, budget_gb: float = 0.0) -> Dict[str, Any]:
    """Everything known about one repository: files, choices, abilities, benchmarks.

    `disk_free_gb` marks a quantization that would fill the disk as not fitting,
    rather than hiding it and leaving the user wondering where it went.
    `budget_gb` is how much VRAM the weights may take; the best level that fits
    inside it is marked as the recommendation.
    """
    key = f"info:{repo}:{int(disk_free_gb)}:{int(budget_gb)}"
    return _cached(key, lambda: _model_info_uncached(repo, disk_free_gb, budget_gb))


def _model_info_uncached(repo: str, disk_free_gb: float = 0.0, budget_gb: float = 0.0) -> Dict[str, Any]:
    try:
        r = _client.get(f"{API}/models/{repo}", params={"blobs": "true"})
        r.raise_for_status()
        raw = r.json()
    except Exception as exc:
        return {"ok": False, "error": f"Could not read {repo} from Hugging Face ({type(exc).__name__})."}

    card = _read_card(raw.get("cardData") or {}, repo)
    files = []
    for s in raw.get("siblings") or []:
        name = s.get("rfilename", "")
        if not name or name.endswith("/"):
            continue
        files.append({"name": name, "size": int(s.get("size") or 0) if s.get("size") else 0})
    tags = raw.get("tags") or []
    names = [f["name"] for f in files]
    cls = classify(repo, tags=tags, pipeline_tag=raw.get("pipeline_tag", ""),
                   files=names, base_model=card.get("base_model", ""))
    fam = family_of(repo) or {}
    return {
        "ok": True, "id": repo, "author": repo.split("/")[0], "name": repo.split("/")[-1],
        "downloads": raw.get("downloads", 0), "likes": raw.get("likes", 0),
        "updated": (raw.get("lastModified") or "")[:10], "gated": bool(raw.get("gated")),
        "license": card.get("license", ""), "languages": card.get("languages", []),
        "section": cls["section"], "reason": cls["reason"], "runtime": cls["runtime"],
        "tasks": cls["tasks"], "needs": cls["needs"],
        "family": fam.get("key", ""), "generation": fam.get("generation", ""),
        "size": fam.get("size", ""), "moe": bool(fam.get("moe")),
        "active_b": fam.get("active_b") or 0.0,
        "version_status": version_status(repo),
        "abilities": abilities(repo, files=names, tags=tags, pipeline_tag=raw.get("pipeline_tag", "")),
        "siblings": siblings(repo),
        "files": files, **_pick_files(repo, files, cls, disk_free_gb, budget_gb),
        "benchmarks": benchmarks(repo),
        "summary": _card_summary(raw.get("cardData") or {}),
    }


def _read_card(card: Dict[str, Any], repo: str) -> Dict[str, Any]:
    """Card front-matter, with base_model normalised to a plain string."""
    out = dict(card or {})
    bm = out.get("base_model")
    if isinstance(bm, list):
        out["base_model"] = bm[0] if bm else ""
    return out


def _card_summary(card: Dict[str, Any]) -> str:
    for key in ("model_summary", "description", "short_description"):
        v = card.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()[:300]
    return ""


def _default_budget_gb() -> float:
    """The largest model worth recommending on this machine, in GB.

    Budgeted against *total* VRAM, not free. Free VRAM is whatever happens to be
    unoccupied at this instant — on a laptop the desktop compositor alone holds a
    gigabyte — so budgeting on free memory would suggest a model that then fails
    to load, and would suggest a different one on every refresh.

    Two thirds of the card, less a gigabyte for the KV cache and a projector.
    A CPU-only machine returns 0, and `pick_recommended` then recommends the
    smallest build instead, because without a GPU the download is what costs.
    """
    from . import machine
    prof = machine.profile()
    total = prof.get("vram_total_mb") or 0
    if not total:
        return 0.0
    return round(max(0.0, (total * 0.66 - 900) / 1024.0), 2)


def pick_recommended(choices: List[Dict[str, Any]], budget_gb: float) -> Optional[Dict[str, Any]]:
    """Which level to offer first, or None when none of them can be used.

    On a machine with a GPU that is the highest precision that still fits, which
    is what "best download" means to someone with 8 GB of VRAM. On a machine
    without one it is the smallest usable build: nothing is too slow to run on
    the CPU, but everything costs disk and time to fetch.
    """
    usable = [c for c in choices if not c.get("broken") and c.get("fits_disk", True)
              and c.get("fit") != "no"]
    if not usable:
        return None
    # A model that fits on the card beats one that has to stream from RAM, and
    # among equals the most precise build wins. Only when nothing fits on the GPU
    # does the smallest build win, since then the download is the cost that can
    # actually be avoided.
    usable.sort(key=lambda c: (0 if c.get("fit") == "gpu" else 1,
                               c.get("size", 0) if not budget_gb else 0,
                               -c.get("bits", 0.0) if budget_gb else 0,
                               c.get("size", 0)))
    return usable[0]


def _fit_of(size_bytes: int, budget_gb: float) -> str:
    """Where a model of this size can actually run: gpu, ram, or neither.

    "ram" is not a failure. llama.cpp keeps whatever fits on the card and streams
    the rest from system memory, so a 16 GB model on an 8 GB card runs — just
    slower, because every token touches memory it did not fit in. Saying "will
    not fit" to someone with 31 GB of RAM would be wrong, and refusing to offer
    the model would be worse.
    """
    if not budget_gb:
        return "ram"                      # no GPU: everything runs from RAM
    from . import machine
    prof = machine.profile()
    ram_gb = (prof.get("ram_free_mb") or 0) / 1024.0
    size_gb = size_bytes / 1e9
    if size_gb <= budget_gb:
        return "gpu"
    return "ram" if size_gb <= ram_gb * 0.85 else "no"


def _pick_files(repo: str, files: List[Dict[str, Any]], cls: Dict[str, Any],
                disk_free_gb: float = 0.0, budget_gb: float = 0.0) -> Dict[str, Any]:
    """What this repository offers: quantization choices plus the files needed with them.

    A GGUF repository holds one file per quantization, so those are *choices*, not
    files: `gguf.groups()` turns them into one entry per level, each carrying every
    shard it needs and its true total size. Anything the runtime cannot do without
    (projector, VAE, text encoder) is listed separately as `required`, because it
    comes along automatically and is not a decision.

    Returns {"choices", "required", "drafts"} where `choices` is empty when the
    studio has no engine for this kind of model, and every entry carries the
    download URL so the client never has to build one.
    """
    names = [f["name"] for f in files]
    required: List[Dict[str, Any]] = []
    choices: List[Dict[str, Any]] = []
    # How much VRAM the weights may take on this machine. Decided here rather
    # than in the browser: guessing in the UI meant offering a quantization that
    # did not fit on the machine the user was standing at.
    room = budget_gb if budget_gb > 0 else _default_budget_gb()

    def add_required(f: Dict[str, Any], role: str) -> None:
        required.append({**f, "role": role, "required": True,
                         "url": f"{HF}/{repo}/resolve/main/{f['name']}"})

    def offer(gs: List[Dict[str, Any]], role: str) -> None:
        for g in gs:
            choices.append({
                "label": g["label"], "role": role, "required": False,
                "dynamic": g["dynamic"], "bits": g["bits"], "shards": g["shards"],
                "size": g["size"], "size_gb": round(g["size"] / 1e9, 2),
                "warning": g["warning"], "broken": g["broken"],
                "files": [{**f, "url": f"{HF}/{repo}/resolve/main/{f['name']}"} for f in g["files"]],
                "name": gguf.first_shard(g["files"])["name"],
                "folder": g["folder"],
                "fits_disk": gguf.fits_disk(g["size"], disk_free_gb * 1e9),
                "fits": (not room) or g["size"] <= room * 1e9,
                "fit": _fit_of(g["size"], room),
            })
        best = pick_recommended(choices, room)
        if best:
            best["recommended"] = True

    section, runtime = cls["section"], cls["runtime"]
    ggufs = [f for f in files if f["name"].lower().endswith(".gguf")]

    if runtime == "llama" or section in ("chat", "translate", "vision"):
        offer(gguf.groups(files), "model")
        for f in _one_projector(files):
            add_required(f, "mmproj")
        # A few publishers ship the BPE vocabulary as a GGUF; llama.cpp loads it
        # when present and falls back to its own copy when it is not.
        for f in ggufs:
            if "tokenizer" in f["name"].lower():
                add_required(f, "aux")
    elif section == "image":
        offer(gguf.groups(files), "diffusion")
        for f in files:
            n = f["name"].lower().rsplit("/", 1)[-1]
            if n.endswith((".safetensors", ".ckpt", ".gguf")) and re.match(r"(vae|ae)[-_.]", n):
                add_required(f, "vae")
    elif section == "speech":
        weights = [f for f in files if f["name"].rsplit("/", 1)[-1] in ("model.bin", "model.safetensors")]
        for f in weights:
            add_required(f, "model")
        for f in files:
            n = f["name"].lower()
            if n.endswith((".json", ".txt")) and "/" not in n:
                add_required(f, "aux")
    elif section == "music":
        for f in ggufs + [x for x in files if x["name"].lower().endswith(".safetensors")]:
            n = f["name"].lower()
            if "tokenizer" in n or "imatrix" in n:
                continue
            add_required(f, "vae" if "vae" in n else "embedding" if "embed" in n else "diffusion")

    return {"choices": choices, "required": required, "drafts": gguf.draft_modules(files),
            "files": names, "budget_gb": room}


def _one_projector(files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Which single projector to take from a repository that ships several.

    Publishers offer `mmproj` in F32, BF16 and F16, and downloading all three
    costs a gigabyte for no gain. F16 is the smallest of the three that llama.cpp
    itself is tested with, so it wins; F32 is only reached when it is the only
    one offered. One file, never three.
    """
    projs = [f for f in files if gguf.is_projector(f["name"])]
    if not projs:
        return []

    def rank(f: Dict[str, Any]) -> Tuple[int, int]:
        tail = f["name"].lower()
        for i, kind in enumerate(("f16", "bf16", "f32")):
            if kind in tail:
                return (i, f.get("size") or 0)
        return (9, f.get("size") or 0)

    return [min(projs, key=rank)]


# ─────────────────────────────────────────────────────────────
# Benchmarks, read out of the model card
# ─────────────────────────────────────────────────────────────
# Names that show up in the comparison tables people put in model cards. A table
# is only treated as a benchmark table when it contains several of these, which
# keeps file listings and feature lists out.
_BENCH_HINTS = (
    "mmlu", "gsm8k", "humaneval", "ifeval", "math", "arc", "hellaswag", "truthfulqa", "winogrande",
    "bbh", "gpqa", "mmmu", "docvqa", "chartqa", "aime", "livecodebench", "swe-bench", "tau", "mmlu-pro",
    "mt-bench", "arena", "bleu", "comet", "chrf", "wmt", "flores", "spider", "mbpp", "ruler", "longbench",
)

_TAG_RE = re.compile(r"<[^>]+>")


def _cells(row_html: str) -> List[str]:
    """Text of each cell in one table row, tags stripped and entities decoded."""
    cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, re.S | re.I)
    return [html.unescape(_TAG_RE.sub("", c)).strip() for c in cells]


def _md_rows(text: str) -> List[List[str]]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(set(c) <= set("-: ") for c in cells):        # the |---|---| separator
            continue
        rows.append(cells)
    return rows


def _number(text: str) -> Optional[float]:
    """A score from a table cell, or None when it is not one.

    Cards decorate numbers freely: `79.1`, `**79.1**`, `79.1%`, `79.1 ↑`. Only the
    first form of each is a score; a range like `1.2-3.4` or a footnote marker is
    not, and guessing there would put a wrong number in front of the user.
    """
    cleaned = _TAG_RE.sub("", html.unescape(text or "")).strip()
    cleaned = re.sub(r"\*\*|__|`", "", cleaned).strip()
    m = re.match(r"^(\d{1,3}(?:\.\d+)?)\s*(?:%|\\?%)?$", cleaned)
    return float(m.group(1)) if m else None


def _benchmark_tables(markdown: str) -> List[List[List[str]]]:
    """Every table in the card that looks like a benchmark comparison."""
    tables: List[List[List[str]]] = []
    for block in re.findall(r"<table.*?</table>", markdown, re.S | re.I):
        rows = [_cells(r) for r in re.findall(r"<tr.*?</tr>", block, re.S | re.I)]
        rows = [r for r in rows if any(c for c in r)]
        if len(rows) >= 3:
            tables.append(rows)
    for block in re.findall(r"(?:^\|.*\|\s*$\n?)+", markdown, re.M):
        rows = _md_rows(block)
        if len(rows) >= 3:
            tables.append(rows)
    out = []
    for rows in tables:
        joined = " ".join(" ".join(r) for r in rows).lower()
        if sum(1 for h in _BENCH_HINTS if h in joined) >= 2:
            out.append(rows)
    return out


def _column_for(header: List[str], repo: str) -> int:
    """Which column of the table is this model? -1 when it cannot be told.

    Cards usually compare several models, so showing the wrong column would be
    worse than showing nothing. Two passes, because publishers write the header
    three different ways for the same model:

        Qwen3.5-4B              the repository name, as published
        Qwen3.5-4B (Q4_K_M)     name plus the build
        Qwen_Qwen3.5-4B         bartowski's <owner>_<model> convention

    The first pass demands a whole-cell or model-name match. The second relaxes to
    a substring, but only for names long enough that a coincidence is unlikely.
    """
    name = repo.split("/")[-1].lower()
    want = {repo.lower(), name, name.replace("-gguf", ""), name.replace("_", "-"),
            name.replace("-gguf", "").replace("_", "-")}
    want |= {w.replace("_", "-") for w in want}
    want = {w for w in want if w}
    for i, h in enumerate(header):
        h2 = h.strip().lower().replace("_", "-")
        if h2 and h2 in want:
            return i
    for i, h in enumerate(header):
        h2 = h.strip().lower().replace("_", "-")
        if not h2 or len(h2) < 4:
            continue
        if any(w in h2 or h2 in w for w in want if len(w) > 3):
            return i
    return -1


def _is_group_row(row: List[str]) -> bool:
    """Is this a sub-heading inside the table ("Knowledge & STEM") rather than a score?

    Qwen's cards put their benchmarks in sections with a row that has a label and
    no numbers anywhere. Keeping that label is what turns 24 flat numbers into
    something a person can read.
    """
    return bool(row and row[0].strip()) and not any(c.strip() for c in row[1:])


def benchmarks(repo: str, limit: int = 40) -> List[Dict[str, Any]]:
    """Benchmark rows for this model, read from its card's comparison tables.

    Returns [{"name", "score", "unit", "group", "beat", "compared"}] and [] when
    the card has no usable table — an empty list is honest, a guessed number would
    not be. `beat`/`compared` say how this model placed against the other models
    in the same row of the same table, which is the part a raw score cannot tell
    you: 79 on a hard benchmark may be better than 85 on an easy one.
    """
    card = _cached(f"card:{repo}", lambda: _read_card_text(repo))
    if not card:
        return []
    found: Dict[str, Dict[str, Any]] = {}
    for rows in _benchmark_tables(card):
        header = rows[0]
        col = _column_for(header, repo)
        if col < 0:
            continue
        others = [i for i in range(1, len(header)) if i != col and header[i].strip()]
        group = ""
        for row in rows[1:]:
            if _is_group_row(row):
                group = row[0].strip()[:40]
                continue
            label = re.sub(r"\s+", " ", _TAG_RE.sub("", row[0].strip()))
            if not label or len(label) > 60:
                continue
            # The first cell is the label; a table with no leading empty column
            # puts the model names there instead, so bail out rather than
            # reporting "Qwen3.5-4B  79.1" as a benchmark name.
            if _number(label) is not None:
                continue
            value = _number(row[col]) if len(row) > col else None
            if value is None:
                continue
            key = label.lower()
            # The same benchmark often appears in several tables; keep the first.
            found.setdefault(key, {"name": label, "score": value, "unit": "%", "group": group,
                                   "beat": 0, "compared": 0})
            rivals = [_number(row[i]) for i in others if len(row) > i]
            rivals = [v for v in rivals if v is not None]
            if rivals:
                found[key]["compared"] += 1
                if value >= max(rivals):
                    found[key]["beat"] += 1
    out = list(found.values())
    out.sort(key=lambda r: (r["group"].lower(), r["name"].lower()))
    return out[:limit]


def _read_card_text(repo: str) -> str:
    for name in ("README.md", "README_EN.md", "modelcard.md"):
        try:
            r = _client.get(f"{HF}/{repo}/raw/main/{name}")
            if r.status_code == 200 and r.text:
                return r.text
        except Exception:
            continue
    return ""


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
