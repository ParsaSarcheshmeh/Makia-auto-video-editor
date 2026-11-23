"""Reading GGUF file names: quantizations, shards, and what a model actually needs.

A Hugging Face GGUF repository is not one file per model. It is a pile of files
with names that encode two independent things, and getting either wrong means
downloading a model that cannot be loaded:

    quantization   `Qwen3.5-4B-UD-Q4_K_XL.gguf` -> the UD- family, level Q4_K_XL
    sharding        `...-UD-Q4_K_XL-00002-of-00004.gguf` -> one of four parts

Two things changed at Unsloth in 2026 and both broke the simple "offer every
.gguf as a choice" approach:

1. **Unsloth Dynamic quants.** A `UD-` prefix on the level means the important
   tensors (attention, the router, embeddings) kept a higher precision than the
   bulk, so a `UD-Q4_K_XL` beats a plain `Q4_K_M` of nearly the same size. Only
   the `UD-` builds get the finer `_L`/`_S`/`_XL`/`_M` size tiers. They are not a
   separate repository: they sit in the ordinary `*-GGUF` repository next to the
   standard quants.

2. **Sharded files in per-quantization folders.** Any model too big for one
   file is split by `llama-gguf-split` into `-00001-of-00004` parts, and Unsloth
   puts each quantization in its own folder (`UD-Q4_K_XL/…`). Picking one file out
   of that set downloads a model llama.cpp cannot open, because it expects the
   remaining shards under exactly the same names beside it.

So this module's job is to turn a flat file list into **quantization groups**:
one entry per real choice, each carrying every shard it needs, its true total
size, and a warning when the level is known to misbehave.

The rule everything else follows: a group is complete only when its shards are
contiguous from `00001` to `-of-0000N`. Anything else is shown as incomplete and
is not offered, because a partial model is worse than none.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────
# Quantization levels
# ─────────────────────────────────────────────────────────────
# The trailing token of a llama.cpp file name is the quantization: `Q4_K_M`,
# `IQ4_XS`, `BF16`, `F16`, `MXFP4_MOE`. Everything before it is the model name,
# which is why we only ever look at the last one or two dash-separated pieces.
_LEVEL = r"(BF16|F16|F32|FP16|FP32|MXFP\d[A-Z0-9_]*|(?:I?Q\d(?:_[A-Z0-9]+)+)|Q\d(?:_[A-Z0-9]+)+|TQ\d(?:_[A-Z0-9]+)+)"
_QUANT_RE = re.compile(rf"[-_.](UD-)?({_LEVEL})$", re.I)

# `llama-gguf-split` puts the shard number *after* the quantization, so
# `m-UD-Q4_K_XL-00001-of-00003.gguf` ends in the shard, not in the level. Every
# read of a quantization therefore strips the shard suffix first (`stem_of`), and
# `is_model_file` rejects a file where that suffix is still the tail: a shard
# number there means the level could not be identified, and offering it as an
# unknown quantization would pass a truncated 1/1000th of the model to llama.cpp.

# Dynamic quants are prefixed `UD-`; `UD-Q4_K_XL` and `Q4_K_XL` are different
# builds of the same nominal level and must not be merged into one choice.
DYNAMIC_PREFIX = "UD-"

# Roughly how many bits each level spends per weight. Used only for ordering and
# for the "how much quality am I giving up" line in the UI — never for anything
# that has to be exact.
_LEVEL_BITS: Dict[str, float] = {
    "IQ1_S": 1.1, "IQ1_M": 1.2, "IQ2_XXS": 2.0, "IQ2_XS": 2.1, "IQ2_S": 2.3, "IQ2_M": 2.5,
    "Q2_K": 2.6, "Q2_K_S": 2.7, "Q2_K_XL": 2.9, "IQ3_XXS": 3.0, "IQ3_S": 3.1, "IQ3_M": 3.3,
    "Q3_K_S": 3.4, "Q3_K_M": 3.6, "Q3_K_L": 3.7, "Q3_K_XL": 3.8,
    "IQ4_XS": 4.0, "IQ4_NL": 4.0, "Q4_0": 4.0,
    "Q4_1": 4.1, "Q4_K_S": 4.3, "Q4_K_M": 4.6, "Q4_K_L": 4.8, "Q4_K_XL": 4.9,
    "Q5_0": 5.0, "Q5_1": 5.1, "Q5_K_S": 5.3, "Q5_K_M": 5.6, "Q5_K_L": 5.8,
    "Q6_K": 6.5, "Q6_K_L": 6.6, "Q8_0": 8.5, "Q8_K_L": 8.6, "Q8_K_XL": 8.7,
    "MXFP4_MOE": 4.0, "BF16": 16.0, "F16": 16.0, "F32": 32.0, "FP16": 16.0, "FP32": 32.0,
}

# Levels Unsloth documents as unsafe below a floor: 1-bit and the smallest 2-bit
# builds lose tool calling, loop on long generations, and return an empty answer
# in non-thinking mode. They still exist, so they are offered — but flagged, and
# never picked as the recommended choice.
BROKEN_BELOW = ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS")

_LEVEL_NOTE: Dict[str, str] = {
    "IQ1_S": "1-bit. Unsloth documents broken tool calling and empty answers — experimental only.",
    "IQ1_M": "1-bit. Unsloth documents broken tool calling and empty answers — experimental only.",
    "IQ2_XXS": "2-bit, the smallest build. Unsloth documents broken tool calling and looping.",
    "IQ2_XS": "2-bit, near the floor. Expect weaker long generations and no tool calling.",
    "IQ2_S": "2-bit. Below the level Unsloth considers safe for long generations.",
    "Q2_K_XL": "The lowest level Unsloth considers safe for tool calling and long answers.",
    "BF16": "Unquantized reference weights: the most accurate and by far the largest.",
}


def stem_of(filename: str) -> str:
    """The file name without its folder, `.gguf` extension or shard suffix.

    The shard suffix has to go before anything else is read off the name: a
    sharded file ends `-UD-IQ1_S-00001-of-00003.gguf`, and looking for the
    quantization at the end of that would find `00003`.
    """
    stem = filename.rsplit("/", 1)[-1]
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    return _SHARD_RE.sub("", stem)


def level_of(filename: str) -> str:
    """`Qwen3.5-4B-UD-Q4_K_XL.gguf` -> `Q4_K_XL` (or "" when there is no level)."""
    m = _QUANT_RE.search(stem_of(filename))
    return m.group(2).upper() if m else ""


def is_dynamic(filename: str) -> bool:
    """Is this an Unsloth Dynamic quant?"""
    m = _QUANT_RE.search(stem_of(filename))
    return bool(m and m.group(1))


def quant_label(filename: str) -> str:
    """The name to show and to sort by: `UD-Q4_K_XL`, `Q4_K_M`, `BF16`, …"""
    stem = stem_of(filename)
    m = _QUANT_RE.search(stem)
    if not m:
        # No recognizable level (an fp32 checkpoint, a merged model, a custom
        # name). Show the last piece of the name so the row is still readable.
        return stem.rsplit("-", 1)[-1].upper()
    return f"{DYNAMIC_PREFIX if m.group(1) else ''}{m.group(2).upper()}"


def bits_of(label: str) -> float:
    """Approximate bits per weight for a quant label (`UD-Q4_K_XL` -> 4.8)."""
    return _LEVEL_BITS.get(label.replace(DYNAMIC_PREFIX, "").upper(), 0.0)


# ─────────────────────────────────────────────────────────────
# Shards
# ─────────────────────────────────────────────────────────────
# `llama-gguf-split --split-max-size N` writes `name-00001-of-00004.gguf`. All
# parts must be present and must keep these exact names next to each other, so
# the shard suffix is part of the identity of the file, not decoration.
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})$")


def shard_of(filename: str) -> Optional[Tuple[int, int]]:
    """`...-00002-of-00004.gguf` -> (2, 4); None when the file is not a shard."""
    stem = filename.rsplit("/", 1)[-1]
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    m = _SHARD_RE.search(stem)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _shard_key(filename: str) -> str:
    """The name without the shard suffix: groups files that belong together."""
    return stem_of(filename)


# Speculative-decoding helpers that sit next to the real weights. They make
# generation faster but they are not the model: llama-server loads them only when
# told to, and picking one of these as "the model" would produce a server that
# answers with a draft module's vocabulary. Recognised by their file names,
# because that is how every publisher ships them:
#     MTP/mtp-<model>-Q4_K_M.gguf          multi-token prediction draft
#     dflash-<model>-Q4_0.gguf             dFlash draft
#     <model>-eagle3-proj-f16.gguf         EAGLE draft
_AUX_RE = re.compile(r"(^|[/._-])(mtp|dflash|eagle|draft)([/._-]|$)", re.I)


def is_auxiliary(name: str) -> bool:
    """Is this a speculative-decoding draft module rather than the model?"""
    return bool(_AUX_RE.search(name)) and "mmproj" not in name.lower()


# ─────────────────────────────────────────────────────────────
# Grouping a repository's GGUFs into real choices
# ─────────────────────────────────────────────────────────────
def is_model_file(name: str) -> bool:
    """Is this a GGUF holding the model's weights?

    Not a projector (`mmproj-*`, needed alongside the model but not a version of
    it), not a tokenizer (`*-tokenizer.gguf`, just a BPE vocabulary) and not a
    speculative-decoding draft module (`mtp-*`, `dflash-*`, `eagle*`).

    A file whose name still ends in a shard number is refused too: the level
    could not be read from it, and a "quantization" with no known level would be
    a truncated 1/1000th of a model offered as a real choice.
    """
    low = name.lower()
    if not low.endswith(".gguf"):
        return False
    tail = low.rsplit("/", 1)[-1]
    if tail.startswith("mmproj") or "tokenizer" in tail or "imatrix" in tail or is_auxiliary(name):
        return False
    return bool(_QUANT_RE.search(stem_of(name)))


def is_projector(name: str) -> bool:
    return name.lower().rsplit("/", 1)[-1].startswith("mmproj")


def draft_modules(files: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Speculative-decoding helpers in this repository, smallest first.

    Not offered for download: llama-server needs none of them and the studio has
    no UI for passing one. They are listed so the model card's file list is
    explained rather than silently ignored.
    """
    out = [{"name": f["name"], "size": f.get("size") or 0} for f in files
           if f["name"].lower().endswith(".gguf") and is_auxiliary(f["name"])]
    out.sort(key=lambda f: f["size"])
    return out


def groups(files: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every downloadable weight choice in a repository, best first.

    `files` is the list `model_info` builds: [{"name", "size"}]. The result is
    one entry per quantization:

        {"label": "UD-Q4_K_XL", "dynamic": True, "bits": 4.8,
         "files": [{"name", "size"}...], "size": 17562, "shards": 1,
         "warning": "", "recommended": False}

    Ordering is by quality (bits) then by size, so the first entry is the best
    pick that fits rather than the first one in the repository's listing. Only
    complete shard sets are returned; an incomplete one is left out entirely,
    because downloading it produces a model that will not load.
    """
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for f in files:
        name = f["name"]
        if not is_model_file(name):
            continue
        key = (_shard_key(name), _quant_dir(name))
        buckets.setdefault(key, []).append(f)

    out: List[Dict[str, Any]] = []
    for (_key, folder), parts in buckets.items():
        parts = sorted(parts, key=lambda f: f["name"])
        shards = [shard_of(f["name"]) for f in parts]
        have = [s[0] for s in shards if s]
        total = shards[0][1] if shards and shards[0] else 1
        # A shard set must be 00001..0000N with nothing missing. A lone file that
        # claims to be one shard of many means the rest were never published.
        if total > 1 and sorted(have) != list(range(1, total + 1)):
            continue
        label = quant_label(parts[0]["name"])
        plain = label.replace(DYNAMIC_PREFIX, "")
        out.append({
            "label": label,
            "dynamic": is_dynamic(parts[0]["name"]),
            "bits": bits_of(label),
            "files": parts,
            "size": sum(f.get("size") or 0 for f in parts),
            "shards": total,
            "folder": folder,
            "warning": _LEVEL_NOTE.get(plain, "") if not is_dynamic(parts[0]["name"])
                      else _DYNAMIC_NOTE.get(plain, _LEVEL_NOTE.get(plain, "")),
            "broken": plain in BROKEN_BELOW,
        })
    # Best quality first, and for equal quality the smaller file first: on a small
    # card the smaller of two equal-quality builds is the one that actually runs.
    out.sort(key=lambda g: (-g["bits"], g["size"]))
    return out


_DYNAMIC_NOTE: Dict[str, str] = {
    "Q2_K_XL": "Unsloth Dynamic 2-bit. The bottom of the dynamic range: fits anything, quality drops.",
    "Q3_K_XL": "Unsloth Dynamic 3-bit: a good fit when VRAM is tight and you want more than 2-bit.",
    "Q4_K_XL": "Unsloth Dynamic 4-bit. The usual sweet spot: measurably more accurate than a plain Q4_K_M of the same size.",
    "Q5_K_XL": "Unsloth Dynamic 5-bit: close to the 8-bit quality on about two thirds of the disk.",
    "Q6_K_XL": "Unsloth Dynamic 6-bit: for machines with room and no patience for loss.",
    "Q8_K_XL": "Unsloth Dynamic 8-bit: essentially lossless, and enormous.",
}


def _quant_dir(name: str) -> str:
    """The folder a quantization lives in, when the publisher used folders.

    Unsloth keeps each level in its own directory (`UD-Q4_K_XL/model-00001-of-…`).
    Two quants can share a level name in different folders, so the folder is part
    of a group's identity.
    """
    return name.rsplit("/", 1)[0] if "/" in name else ""


def first_shard(parts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The file llama.cpp is pointed at: shard 1 of a set, or the only file."""
    for f in parts:
        s = shard_of(f["name"])
        if not s or s[0] == 1:
            return f
    return parts[0]


def fits_disk(size_bytes: int, free_bytes: float) -> bool:
    """Will this choice still fit on disk once written?

    Half the free space is required rather than the exact number: a download that
    fills the disk to the last byte leaves no room for the exported video, and
    the studio writes to the same drive.
    """
    if free_bytes <= 0:
        return True     # unknown, do not block the user
    return size_bytes <= free_bytes * 0.5
