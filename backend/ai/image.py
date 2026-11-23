"""Image generation: stable-diffusion.cpp locally, or a provider.

Local models run through stable-diffusion.cpp: its server (`sd-server`), which
loads the model once and paints picture after picture, or, when the server is
not built or does not answer, `sd-cli`, one process per picture. Both take the
same flags. Each model *family* needs its own, taken from the project's own
docs for that family:

    z-image        8 steps, cfg 1.0     (Qwen3-4B as text encoder)
    flux2-klein    4 steps, cfg 1.0     (Qwen3-4B as text encoder)
    flux3-klein    16 steps, cfg 1.0    (Qwen3-VL-4B as text encoder, the FLUX.2 VAE); fewer steps for drafts and chat pictures
    qwen-image-2.1 20 steps, cfg 6.0    (Qwen3-VL-8B as text encoder)
    qwen-image-2.1-turbo  8 steps, cfg 1.0 and Qwen's fixed sigma schedule (same text encoder)

`--offload-to-cpu` keeps weights in system RAM and moves each part to the GPU
only while it runs, which is what lets a 4-7 GB model work on an 8 GB card.

A provider can also make the picture: any OpenAI-style `/images/generations`
server, or a Stable Diffusion WebUI (A1111/Forge).

Sizes are always multiples of 64 and at most `long_side` on the long edge, as
diffusion models need that, and larger pictures cost much more time.
"""
from __future__ import annotations

import base64
import hashlib
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from . import catalog, clients, llm, router, runtimes
from .subtitles import lang_name

Progress = Optional[Callable[[Dict[str, Any]], None]]

ASPECTS: Dict[str, Tuple[int, int]] = {
    "square": (1, 1), "portrait": (9, 16), "landscape": (16, 9), "photo": (4, 3), "tall": (3, 4),
}
QUALITY_LONG_SIDE = {"draft": 512, "standard": 768, "high": 1024, "ultra": 1344}     # ultra: backgrounds that fill a 1080 x 1920 frame

_STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*-\s*[\d.]+\s*(?:s/it|it/s)")


def size_for(aspect: str, quality: str) -> Tuple[int, int]:
    """(width, height) for an aspect name and quality, multiples of 64."""
    aw, ah = ASPECTS.get(aspect, (1, 1))
    long_side = QUALITY_LONG_SIDE.get(quality, 768)
    scale = long_side / max(aw, ah)
    snap = lambda v: max(256, int(round(v / 64)) * 64)
    return snap(aw * scale), snap(ah * scale)


def steps_for(entry: Dict[str, Any], quality: str = "", quick: bool = False) -> Optional[int]:
    """The step count a picture should be asked for when the model allows shorter schedules, else None (the command line's own
    count stands). A model lists `steps_by_quality` and `quick_steps` in its catalog entry; one that does not (Qwen-Image Turbo, whose
    noise schedule is tied to its 8 steps) is never changed."""
    if quick and entry.get("quick_steps"):
        return int(entry["quick_steps"])
    by = entry.get("steps_by_quality") or {}
    return int(by[quality]) if quality in by else None


def _model_args(entry: Dict[str, Any], negative: str, w: int, h: int) -> List[str]:
    """Everything on the engine's command line except the program, the prompt, the seed and the output file: which model files,
    the picture size and how to sample. The one-shot tool and the server take the same arguments, so both paint the same picture."""
    files = catalog.paths(entry)
    family = entry.get("family", "")
    args = ["--diffusion-model", str(files["diffusion"]), "--vae", str(files["vae"]), "--llm", str(files["llm"]),
            "-W", str(w), "-H", str(h), "--steps", str(entry.get("steps", 8)), "--cfg-scale", str(entry.get("cfg", 1.0)), "--offload-to-cpu"]
    if negative and entry.get("cfg", 1.0) > 1.0:
        args += ["-n", negative]
    if family == "qwen-image-2.1":
        args += ["--sampling-method", "euler", "--fa"]
    elif family == "flux3-klein":
        # The distilled checkpoint: 16 steps, no guidance (the sampler is the one its docs give).
        args += ["--sampling-method", "euler", "--diffusion-fa"]
    elif family == "qwen-image-2.1-turbo":
        # The distilled checkpoint is only valid with its own noise schedule (from the catalog), no guidance and no negative prompt.
        args += ["--sampling-method", "euler", "--fa", "--sigmas", str(entry["sigmas"])]
    else:
        args += ["--diffusion-fa"]
    if max(w, h) >= 1024:
        args += ["--vae-tiling"]
    return args


def _local_command(entry: Dict[str, Any], prompt: str, negative: str, w: int, h: int, seed: int, out: Path) -> List[str]:
    binary = runtimes.sd_cli_bin()
    if not binary:
        raise runtimes.EngineError("stable-diffusion.cpp is not built (run scripts/setup_ai_engines.sh)")
    return [binary, *_model_args(entry, negative, w, h), "-p", prompt, "-s", str(seed), "-o", str(out)]


def _run_server(entry: Dict[str, Any], prompt: str, negative: str, w: int, h: int, seed: int, out: Path, progress: Progress, steps: Optional[int] = None) -> bool:
    """Paint with the engine's server, which stays loaded between pictures. False when there is no server build or it did not
    answer (the caller then paints with the one-shot tool, which is slower but needs nothing running).

    Starting the engine for every picture cost about 16 s a picture on an 8 GB card, of which under 7 s was painting; the server
    pays the loading once. The picture is the same one, pixel for pixel, as the one-shot tool makes from the same seed."""
    binary = runtimes.sd_server_bin()
    if not binary:
        return False
    key = (binary, *_model_args(entry, negative, w, h))
    try:
        with runtimes.sd.use(key) as base:
            if progress:
                progress({"stage": "painting", "percent": 20.0})
            body = {"prompt": prompt, "width": w, "height": h, "seed": seed, "batch_size": 1, **({"steps": steps} if steps else {})}
            resp = httpx.post(base + "/sdapi/v1/txt2img", json=body, timeout=1800)
            resp.raise_for_status()
            images = resp.json().get("images") or []
        if not images:
            return False
        out.write_bytes(base64.b64decode(images[0].split(",", 1)[-1]))
        return out.is_file() and out.stat().st_size > 0
    except Exception:
        runtimes.sd.stop()          # a server that failed once is not trusted with the next picture
        return False


def _run_local(entry: Dict[str, Any], prompt: str, negative: str, w: int, h: int, seed: int, out: Path, progress: Progress, steps: Optional[int] = None) -> None:
    if _run_server(entry, prompt, negative, w, h, seed, out, progress, steps):
        return
    runtimes.free_gpu()
    cmd = _local_command(entry, prompt, negative, w, h, seed, out)
    if steps:
        at = cmd.index("--steps")
        cmd[at + 1] = str(steps)
    steps = steps or int(entry.get("steps", 8))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=runtimes._child_env(), bufsize=1)
    tail: List[str] = []

    def pump() -> None:
        assert proc.stdout
        for line in proc.stdout:
            tail.append(line.rstrip())
            del tail[:-15]
            m = _STEP_RE.search(line)
            if m and progress:
                done, total = int(m.group(1)), int(m.group(2))
                progress({"stage": "painting", "percent": round(20 + 70 * done / max(1, total or steps), 1)})

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        proc.wait(timeout=3600)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise runtimes.EngineError("Image generation took too long and was stopped")
    reader.join(timeout=5)
    if proc.returncode != 0 or not out.is_file():
        raise runtimes.EngineError("Image generation failed:\n" + "\n".join(tail[-6:]))


def enhance_prompt(idea: str, language: str = "en") -> str:
    """Rewrite a short idea (in any language) as a detailed English image prompt."""
    system = (
        "You write prompts for a text-to-image model. Turn the user's idea into one vivid English prompt of 30-60 words: "
        "subject, setting, lighting, camera or art style, colour mood. No lists, no quotes, no explanations: output the prompt only."
    )
    reply = llm.complete("ideas", system, f"Idea ({lang_name(language)}): {idea}", language=language, temperature=0.7, max_tokens=200)
    return reply.text.strip().strip('"') or idea


def generate(
    prompt: str,
    out_dir: Path,
    *,
    aspect: str = "square",
    quality: str = "standard",
    seed: int = -1,
    negative: str = "",
    improve_prompt: bool = False,
    language: str = "en",
    progress: Progress = None,
) -> Dict[str, Any]:
    """Make one picture; returns `{path, name, width, height, prompt, seed, model}`."""
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Describe the picture you want")
    if progress:
        progress({"stage": "preparing", "percent": 3.0})
    if improve_prompt:
        try:
            prompt = enhance_prompt(prompt, language)
        except Exception:
            pass  # a plain prompt still works; the helper model is optional
    w, h = size_for(aspect, quality)
    seed = seed if seed >= 0 else int(time.time() * 1000) % 2_000_000_000
    target = router.resolve("image")
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = steps_for(target.entry or {}, quality) if target.kind == "local" else None
    digest = hashlib.sha1(f"{prompt}|{w}x{h}|{seed}|{target.label}|{steps or ''}".encode()).hexdigest()[:10]
    out = out_dir / f"ai_image_{digest}.png"

    if target.kind == "local":
        _run_local(target.entry or {}, prompt, negative, w, h, seed, out, progress, steps)
    else:
        conn = target.conn_for_provider()
        if progress:
            progress({"stage": "painting", "percent": 20.0})
        data = (clients.a1111_image(conn, prompt, negative, w, h, 20, 6.0, seed) if target.protocol == "a1111"
                else clients.openai_image(conn, target.model, prompt, w, h))
        out.write_bytes(data)
    if progress:
        progress({"stage": "done", "percent": 100.0})
    return {"path": str(out), "name": out.name, "width": w, "height": h, "prompt": prompt, "seed": seed, "model": target.label}
