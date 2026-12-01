"""What this computer can run: GPU memory, RAM, CPU, free disk.

The catalog uses these numbers to say "fits on the GPU", "runs mixed GPU+RAM"
or "too big". Everything is read from standard places (nvidia-smi and
/proc/meminfo), so no extra Python package is needed, and every probe returns
zeros instead of raising when something is missing (no GPU, no nvidia-smi).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from typing import Any, Dict

_cache: Dict[str, Any] = {"at": 0.0, "value": None}
_lock = threading.Lock()
_TTL = 3.0  # seconds; VRAM changes whenever a model loads, so keep it short


def cpu_inference() -> bool:
    """Whether the launcher requested CPU for built-in speech and chat inference."""
    return os.environ.get("VIDEOSTUDIO_CPU_INFERENCE", "") == "1"


def _gpu() -> Dict[str, Any]:
    out = {"gpu_name": "", "vram_total_mb": 0, "vram_free_mb": 0}
    if cpu_inference() or not shutil.which("nvidia-smi"):
        return out
    try:
        raw = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip().splitlines()
        if raw:
            name, total, free = [x.strip() for x in raw[0].split(",")]
            out.update({"gpu_name": name, "vram_total_mb": int(total), "vram_free_mb": int(free)})
    except Exception:
        pass
    return out


_compute_cap: Dict[str, float] = {}


def compute_capability() -> float:
    """The first NVIDIA card's compute capability (8.9 for an RTX 40, 12.0 for an RTX 50), or 0.0 without one. Read once."""
    if "value" not in _compute_cap:
        value = 0.0
        if not cpu_inference() and shutil.which("nvidia-smi"):
            try:
                raw = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
                value = float(raw[0]) if raw else 0.0
            except Exception:
                value = 0.0
        _compute_cap["value"] = value
    return _compute_cap["value"]


def cuda_driver_version() -> float:
    """The highest CUDA version the NVIDIA driver supports (13.0, 12.8 ...), from the header of `nvidia-smi`; 0.0 without one.
    A CUDA program built for a newer version than this does not start, so engine downloads are picked by it."""
    if "cuda" not in _compute_cap:
        value = 0.0
        if not cpu_inference() and shutil.which("nvidia-smi"):
            try:
                import re

                head = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout
                found = re.search(r"CUDA (?:UMD )?Version:\s*([0-9]+\.[0-9]+)", head)      # newer drivers say "CUDA UMD Version"
                value = float(found.group(1)) if found else 0.0
            except Exception:
                value = 0.0
        _compute_cap["cuda"] = value
    return _compute_cap["cuda"]


def any_gpu() -> bool:
    """Is there a graphics card a Vulkan engine could use (NVIDIA, AMD or Intel)? A render node in /dev/dri is the sign."""
    import glob

    return not cpu_inference() and (compute_capability() > 0 or bool(glob.glob("/dev/dri/renderD*")))


def blackwell() -> bool:
    """True on an NVIDIA Blackwell card (RTX 50 and newer, compute capability 10+): the only cards with NVFP4 in hardware."""
    return compute_capability() >= 10.0


def _meminfo() -> Dict[str, int]:
    values: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                values[key] = int(rest.split()[0]) // 1024  # kB -> MB
    except Exception:
        pass
    return values


def profile(models_dir: str | None = None) -> Dict[str, Any]:
    """Snapshot of the machine; cached for a few seconds."""
    with _lock:
        if _cache["value"] is not None and time.time() - _cache["at"] < _TTL:
            return dict(_cache["value"])
    mem = _meminfo()
    value = _gpu()
    value.update({
        "ram_total_mb": mem.get("MemTotal", 0),
        "ram_free_mb": mem.get("MemAvailable", 0),
        "cpu_threads": os.cpu_count() or 1,
        "disk_free_gb": 0.0,
    })
    if models_dir:
        try:
            value["disk_free_gb"] = round(shutil.disk_usage(models_dir).free / 1e9, 1)
        except Exception:
            pass
    with _lock:
        _cache.update({"at": time.time(), "value": value})
    return dict(value)


def fit(size_gb: float, moe: bool = False, prof: Dict[str, Any] | None = None) -> str:
    """Where a model of `size_gb` weights can live on this machine.

    "gpu"    everything fits in free VRAM (with ~1 GB left for the cache),
    "mixed"  weights spill into RAM. Good for mixture-of-experts models, where
             only the few active experts are touched per token, and merely
             slower for dense ones,
    "no"     not even GPU+RAM together have room.
    """
    p = prof or profile()
    need_mb = size_gb * 1024 + 900
    if p["vram_free_mb"] and need_mb <= p["vram_free_mb"]:
        return "gpu"
    if need_mb <= p["vram_free_mb"] + p["ram_free_mb"] * 0.85:
        return "mixed"
    return "no"
