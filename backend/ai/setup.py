"""What a new computer still needs, and getting all of it with one press (the "Set up the studio" card).

`plan(language)` looks at this computer (graphics card, video memory, the system's ffmpeg) and the language of the user's
videos and returns two lists of catalog entries:

    essentials   what subtitles, Auto Edit and sound cleaning cannot work without: ffmpeg (only when the system's is missing
                 or has no libass), the AI engine, one thinking model sized for the card, a speech recogniser (plus the Persian
                 one for Persian), the noise remover;
    extras       everything else worth having: pictures (engine + a model sized for the card), BG Replace / Relight / framing
                 models, only-my-voice, upscaler, frame interpolation, the model that watches the video, speakers, the
                 thinking-sound detector, music.

Each item says whether it is there, what is still to download, and any running download or build. `install(ids)` fetches the
chosen ones ONE AFTER ANOTHER in a background thread (several big downloads at once only share the same connection, and a
build should not compete with them); a failure is recorded and the queue carries on with the next.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional

from . import catalog, download, machine, runtimes, tools

_queue: List[str] = []
_failed: Dict[str, str] = {}
_lock = threading.Lock()
_worker: Optional[threading.Thread] = None


@lru_cache(maxsize=1)
def _system_ffmpeg_ok() -> bool:
    """Does an ffmpeg on PATH have what the studio needs: libass (burned subtitles) and x264?"""
    if not shutil.which("ffmpeg"):
        return False
    try:
        filters = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, timeout=20).stdout
        encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return " subtitles " in filters and "libx264" in encoders


def _brain_model() -> str:
    """The Auto Edit model for this card: the one already installed, else NVFP4 E4B on Blackwell, E4B with 6 GB of video
    memory or more, E2B below that (or without a card: E2B is the one that stays usable on the processor)."""
    for model_id in ("gemma-4-e4b-qat-nvfp4", "gemma-4-e4b-qat", "gemma-4-e2b-qat"):
        entry = catalog.get(model_id)
        if entry and catalog.is_installed(entry):
            return model_id
    vram = machine.profile().get("vram_total_mb", 0)
    if machine.blackwell() and vram >= 7500:
        return "gemma-4-e4b-qat-nvfp4"
    return "gemma-4-e4b-qat" if vram >= 6000 else "gemma-4-e2b-qat"


def _picture_model() -> str:
    for model_id in ("flux3-klein", "qwen-image-2.1-turbo", "z-image-turbo"):
        entry = catalog.get(model_id)
        if entry and catalog.is_installed(entry):
            return model_id
    return "flux3-klein" if machine.profile().get("vram_total_mb", 0) >= 7500 else "z-image-turbo"


_WHY = {
    "ffmpeg-static": "Reads, cuts and saves every video. Your system's ffmpeg is missing or cannot draw subtitles.",
    "llama-engine": "Runs the AI models below.",
    "gemma-4-e4b-qat-nvfp4": "The AI that fixes subtitles, plans Auto Edit and checks every picture (fastest build for your RTX 50 card).",
    "gemma-4-e4b-qat": "The AI that fixes subtitles, plans Auto Edit and checks every picture.",
    "gemma-4-e2b-qat": "The AI that fixes subtitles, plans Auto Edit and checks every picture (the smaller build, for your card).",
    "whisper-large-v3-turbo": "Writes the subtitles from the speech, in about 100 languages.",
    "whisper-small": "Writes the subtitles from the speech (the small build: there is no graphics card for the big one).",
    "shenava-koochik": "Writes Persian subtitles with half the mistakes of Whisper.",
    "deepfilternet3": "Removes hiss, hum and room noise from the voice.",
    "sd-engine": "Runs the picture models.",
    "flux3-klein": "Paints the pictures Auto Edit puts in your video, and new backgrounds (the newest and fastest of the picture models).",
    "qwen-image-2.1-turbo": "Paints the pictures Auto Edit puts in your video, and new backgrounds.",
    "z-image-turbo": "Paints the pictures Auto Edit puts in your video, and new backgrounds (the build that fits your card).",
    "subject-models": "BG Replace, Relight, and push-ins that aim at your face.",
    "voice-models": "Takes other people's voices out of your recording.",
    "realesrgan-ncnn": "Sharpens pictures and small videos with AI.",
    "rife-ncnn": "Smooth slow motion and 60 fps.",
    "timelens2-2b": "Watches the video for moments you are not presenting, so they can be cut.",
    "speaker-engine": "Tells speakers apart in a video with several people.",
    "filler-detector": "Hears umm and emm so they can be cut (prepared on this computer, 10-20 minutes).",
    "music-engine": "Makes background music locally (built on this computer, needs developer tools).",
    "acestep-turbo": "The music model the music engine uses.",
    "acestep-turbo-lite": "A smaller music model for PCs with less graphics memory.",
}


def _ids(language: str) -> Dict[str, List[str]]:
    vram = machine.profile().get("vram_total_mb", 0)
    gpu = vram > 0
    essentials = [] if _system_ffmpeg_ok() else ["ffmpeg-static"]
    essentials += ["llama-engine", _brain_model(), "whisper-large-v3-turbo" if gpu else "whisper-small"]
    if (language or "").split("-")[0] == "fa":
        essentials.append("shenava-koochik")
    essentials.append("deepfilternet3")
    extras = ["sd-engine", _picture_model(), "subject-models", "voice-models", "realesrgan-ncnn", "rife-ncnn", "timelens2-2b",
              "speaker-engine", "filler-detector", "music-engine", "acestep-turbo" if vram >= 7500 else "acestep-turbo-lite"]
    return {"essentials": essentials, "extras": extras}


def _installed(entry: Dict[str, Any]) -> bool:
    if entry["id"] == "llama-engine" and runtimes.llama_server_bin():
        return True             # a llama.cpp built or installed some other way counts too
    if entry["id"] == "ffmpeg-static" and _system_ffmpeg_ok():
        return True
    return catalog.is_installed(entry)


def _item(model_id: str, jobs: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    entry = catalog.get(model_id)
    if not entry:
        return None
    installed = _installed(entry)
    missing = 0.0 if installed else round(sum(s["size_gb"] for s in entry["files"] if s["role"] == "archive" or not catalog._complete(s)) or entry["size_gb"], 3)
    return {"id": model_id, "name": entry["name"], "why": _WHY.get(model_id, entry.get("note", "")[:140]), "installed": installed,
            "missing_gb": missing, "build": bool(entry.get("build")), "needs": tools.missing_needs(entry) if entry.get("build") else [],
            "license": entry.get("license", ""), "download": jobs.get(model_id), "queued": model_id in _queue, "failed": _failed.get(model_id, "")}


def plan(language: str = "en") -> Dict[str, Any]:
    jobs = {j["id"]: j for j in download.active()}
    ids = _ids(language)
    out = {k: [i for i in (_item(m, jobs) for m in v) if i] for k, v in ids.items()}
    prof = machine.profile()
    try:
        catalog.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        disk = round(shutil.disk_usage(catalog.MODELS_DIR).free / 1e9, 1)
    except OSError:
        disk = 0.0
    out["machine"] = {"gpu": prof.get("gpu_name", ""), "vram_gb": round(prof.get("vram_total_mb", 0) / 1024, 1),
                      "disk_free_gb": disk, "system_ffmpeg": _system_ffmpeg_ok()}
    out["ready"] = all(i["installed"] for i in out["essentials"])
    out["busy"] = bool(_queue) or any(j["state"] in ("queued", "running", "installing") for j in jobs.values())
    return out


def _wait(model_id: str) -> str:
    """Wait for the download or build of `model_id` to end; "" when it worked, else the error."""
    while True:
        job = download.get(model_id)
        if not job or job["state"] == "done":
            return ""
        if job["state"] in ("error", "cancelled"):
            return job.get("error") or job["state"]
        time.sleep(1.0)


def _run() -> None:
    global _worker
    while True:
        with _lock:
            if not _queue:
                _worker = None
                return
            model_id = _queue[0]
        try:
            entry = catalog.get(model_id)
            if entry and not _installed(entry):
                catalog.install(model_id)
                error = _wait(model_id)
            else:
                error = ""
        except Exception as exc:        # a missing build tool, an unknown id: recorded, and the queue goes on
            error = str(exc)
        with _lock:
            if error:
                _failed[model_id] = error[:400]
            else:
                _failed.pop(model_id, None)
            if _queue and _queue[0] == model_id:
                _queue.pop(0)


def install(ids: List[str]) -> Dict[str, Any]:
    """Add `ids` (catalog ids) to the queue, in that order, and start working through it."""
    global _worker
    known = {e["id"] for e in catalog.all_entries()}
    with _lock:
        for model_id in ids:
            if model_id in known and model_id not in _queue:
                _queue.append(model_id)
                _failed.pop(model_id, None)
        if _queue and _worker is None:
            _worker = threading.Thread(target=_run, name="setup-queue", daemon=True)
            _worker.start()
        return {"queue": list(_queue)}


def stop() -> None:
    """Empty the queue and stop what is downloading or building now."""
    with _lock:
        current = list(_queue)
        _queue.clear()
    for model_id in current:
        download.cancel(model_id)
