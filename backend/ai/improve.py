"""Make a video look better: AI upscaling, AI frame interpolation, smooth
stabilization and a measured auto-enhance.

Stages run in a fixed order, each reading the previous stage's file:

    stabilize    ffmpeg vid.stab, two passes (detect motion, then smooth it);
    upscale      Real-ESRGAN (ncnn/Vulkan): frames out, AI-enlarged, re-encoded
                 with the original sound;
    interpolate  RIFE (ncnn/Vulkan): invents in-between frames for smoother
                 motion (30 -> 60 fps) or slow motion;
    enhance      measured exposure/contrast/colour correction (no model: it
                 reads real luma and saturation statistics from the footage).

The neural stages work on extracted JPEG frames in a temp folder that is always
removed afterwards. A clip is limited to MAX_FRAMES frames per neural stage so
a long video cannot fill the disk; trim first for longer ones.

Denoise, deband, CAS sharpening and plain Lanczos scaling already live in the
Quality tab, so they are not repeated here.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from editor import _video_encoder_args, probe_media
from . import runtimes

ROOT = Path(__file__).resolve().parents[2]
ENGINES = ROOT / "engines"
REALESRGAN = ENGINES / "realesrgan" / "realesrgan-ncnn-vulkan"
REALESRGAN_MODELS = ENGINES / "realesrgan" / "models"
RIFE_DIR = ENGINES / "rife"

Progress = Optional[Callable[[Dict[str, Any]], None]]

MAX_FRAMES = 5400            # 3 minutes at 30 fps
MAX_PIXELS = 3840 * 2160


class ImproveError(RuntimeError):
    """A stage failed; the message is shown to the user."""


def _rife_bin() -> Optional[Path]:
    for p in RIFE_DIR.glob("**/rife-ncnn-vulkan"):
        return p
    return None


def engines() -> Dict[str, Any]:
    vidstab = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    rife = _rife_bin()
    return {
        "realesrgan": REALESRGAN.is_file(),
        "rife": bool(rife),
        "vidstab": "vidstabdetect" in vidstab,
    }


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def _run(cmd: List[str], what: str, timeout: int = 7200) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise ImproveError(f"{what} failed: {proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else proc.returncode}")


def _count_files(folder: Path) -> int:
    try:
        return sum(1 for _ in folder.iterdir())
    except OSError:
        return 0


def _watch_progress(folder: Path, total: int, cb: Progress, stage: str, lo: float, hi: float, stop: threading.Event) -> None:
    """Report percent from how many output frames exist while an engine runs."""
    started = time.time()
    while not stop.wait(1.0):
        done = _count_files(folder)
        if cb and total:
            frac = min(1.0, done / total)
            eta = (time.time() - started) / frac * (1 - frac) if frac > 0.02 else None
            cb({"stage": stage, "percent": round(lo + (hi - lo) * frac, 1), "eta": round(eta) if eta else None})


def _extract_frames(src: Path, dst: Path, fps: float, start: float, length: float) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}"]
    if length > 0:
        cmd += ["-t", f"{length:.3f}"]
    cmd += ["-i", str(src), "-an", "-vf", f"fps={fps:.5f}", "-q:v", "2", str(dst / "%06d.jpg")]
    _run(cmd, "Reading the frames")
    return _count_files(dst)


def _encode(frames: Path, pattern: str, fps: float, audio_src: Optional[Path], out: Path, *, start: float, length: float,
            audio_filter: str = "", scale_to: Optional[str] = None, intermediate: bool = False) -> None:
    cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps:.5f}", "-i", str(frames / pattern)]
    if audio_src is not None:
        cmd += ["-ss", f"{start:.3f}"] + (["-t", f"{length:.3f}"] if length > 0 else []) + ["-i", str(audio_src)]
    cmd += ["-map", "0:v"] + (["-map", "1:a?"] if audio_src is not None else [])
    if scale_to:
        cmd += ["-vf", scale_to]
    cmd += (["-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-pix_fmt", "yuv420p"] if intermediate
            else _video_encoder_args("mp4", "high"))
    if audio_src is not None:
        cmd += ["-c:a", "aac", "-b:a", "192k"] + (["-af", audio_filter] if audio_filter else []) + ["-shortest"]
    cmd += ["-movflags", "+faststart", str(out)]
    _run(cmd, "Saving the video")


# ─────────────────────────────────────────────────────────────
# Stages
# ─────────────────────────────────────────────────────────────
def stabilize(src: Path, out: Path, smoothing: int, cb: Progress) -> None:
    """Two-pass vid.stab: measure camera shake, then smooth it out."""
    smoothing = int(min(60, max(5, smoothing)))
    with tempfile.TemporaryDirectory(prefix="vs_stab_") as tmp:
        trf = Path(tmp) / "motion.trf"
        if cb:
            cb({"stage": "stabilizing", "percent": 5.0})
        _run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf",
              f"vidstabdetect=shakiness=6:accuracy=15:result={trf}", "-f", "null", "-"], "Measuring camera shake")
        if cb:
            cb({"stage": "stabilizing", "percent": 45.0})
        _run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf",
              f"vidstabtransform=input={trf}:smoothing={smoothing}:optzoom=1:interpol=bicubic,unsharp=5:5:0.6:3:3:0.3",
              *_video_encoder_args("mp4", "high"), "-c:a", "copy", "-movflags", "+faststart", str(out)], "Smoothing the motion")


def upscale(src: Path, out: Path, *, scale: int, model: str, start: float, length: float, cb: Progress,
            lo: float = 10.0, hi: float = 85.0) -> Dict[str, Any]:
    """AI upscale with Real-ESRGAN. `model`: "fast" (video model) or "photo" (x4plus, slower, sharper on real scenes)."""
    if not REALESRGAN.is_file():
        raise ImproveError("The Real-ESRGAN engine is not installed. Install it in AI Models.")
    info = probe_media(src)
    scale = int(scale) if int(scale) in (2, 3, 4) else 2
    while info["width"] * info["height"] * scale * scale > MAX_PIXELS and scale > 2:
        scale -= 1
    if info["width"] * info["height"] * scale * scale > MAX_PIXELS:
        raise ImproveError("This video is already large; it cannot be upscaled further here.")
    seconds = length or max(0.0, info["duration"] - start)
    if seconds * info["fps"] > MAX_FRAMES:
        raise ImproveError(f"That is more than {MAX_FRAMES} frames. Trim it to {int(MAX_FRAMES / info['fps'] / 60)} minutes or less first.")
    runtimes.free_gpu()
    with tempfile.TemporaryDirectory(prefix="vs_up_") as tmp:
        frames_in, frames_out = Path(tmp) / "in", Path(tmp) / "out"
        frames_out.mkdir()
        if cb:
            cb({"stage": "reading", "percent": lo})
        total = _extract_frames(src, frames_in, info["fps"], start, length)
        if not total:
            raise ImproveError("No frames could be read from this video")
        photo = model == "photo"
        engine_scale = 4 if photo else scale
        name = "realesrgan-x4plus" if photo else "realesr-animevideov3"
        stop = threading.Event()
        watcher = threading.Thread(target=_watch_progress, args=(frames_out, total, cb, "upscaling", lo + 5, hi, stop), daemon=True)
        watcher.start()
        try:
            _run([str(REALESRGAN), "-i", str(frames_in), "-o", str(frames_out), "-n", name, "-s", str(engine_scale),
                  "-m", str(REALESRGAN_MODELS), "-f", "jpg", "-j", "2:2:2"], "AI upscaling", timeout=14400)
        finally:
            stop.set()
        target_w = info["width"] * scale
        target_h = info["height"] * scale
        fit = f"scale={target_w}:{target_h}:flags=lanczos" if photo and scale != 4 else None
        if cb:
            cb({"stage": "encoding", "percent": hi + 2})
        _encode(frames_out, "%06d.jpg", info["fps"], src, out, start=start, length=length, scale_to=fit)
    return {"scale": scale, "frames": total, "width": info["width"] * scale, "height": info["height"] * scale}


def interpolate(src: Path, out: Path, *, factor: int, mode: str, start: float, length: float, cb: Progress,
                lo: float = 10.0, hi: float = 85.0) -> Dict[str, Any]:
    """RIFE frame interpolation. mode "smooth" raises the frame rate; "slowmo" keeps it and stretches time."""
    rife = _rife_bin()
    if not rife:
        raise ImproveError("The RIFE engine is not installed. Install it in AI Models.")
    factor = 4 if int(factor) >= 4 else 2
    info = probe_media(src)
    seconds = length or max(0.0, info["duration"] - start)
    if seconds * info["fps"] > MAX_FRAMES / 2:
        raise ImproveError("Interpolation doubles the frames: trim the video to 90 seconds or less first.")
    runtimes.free_gpu()
    model = "rife-v4.6" if (rife.parent / "rife-v4.6").is_dir() else next((p.name for p in sorted(rife.parent.glob("rife-v4*"))), "rife-v4.6")
    with tempfile.TemporaryDirectory(prefix="vs_rife_") as tmp:
        frames_in, frames_out = Path(tmp) / "in", Path(tmp) / "out"
        frames_out.mkdir()
        total = _extract_frames(src, frames_in, info["fps"], start, length)
        if total < 2:
            raise ImproveError("Not enough frames to interpolate")
        target = total * factor
        stop = threading.Event()
        watcher = threading.Thread(target=_watch_progress, args=(frames_out, target, cb, "interpolating", lo, hi, stop), daemon=True)
        watcher.start()
        try:
            _run([str(rife), "-i", str(frames_in), "-o", str(frames_out), "-m", str(rife.parent / model), "-n", str(target),
                  "-f", "%08d.jpg"], "AI interpolation", timeout=14400)
        finally:
            stop.set()
        if cb:
            cb({"stage": "encoding", "percent": hi + 2})
        if mode == "slowmo":
            _encode(frames_out, "%08d.jpg", info["fps"], None, out, start=start, length=length)
        else:
            _encode(frames_out, "%08d.jpg", min(120.0, info["fps"] * factor), src, out, start=start, length=length)
    return {"factor": factor, "frames": target, "mode": mode}


# ─────────────────────────────────────────────────────────────
# Measured auto-enhance
# ─────────────────────────────────────────────────────────────
_STAT = re.compile(r"lavfi\.signalstats\.(YMIN|YMAX|YAVG|SATMAX)=([\d.]+)")
MAX_STRETCH = 0.10          # the most the black point is raised / the white point lowered (a share of the full range)
COLOURLESS = 45.0           # the most colourful pixel of a frame, below which a picture really has no colour in it
MAX_COLOUR = 1.15


def measure(src: Path, duration: float, samples: int = 10) -> Dict[str, float]:
    """The darkest, brightest and average luma and the strongest colour of frames spread across the clip (each averaged over
    the frames, on a 320-wide copy so a stray pixel does not count)."""
    fps_sample = max(0.05, samples / max(1.0, duration))
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-an", "-vf", f"fps={fps_sample:.4f},scale=320:-2,signalstats,"
         "metadata=print:file=-", "-f", "null", "-"], capture_output=True, text=True, timeout=300)
    sums: Dict[str, List[float]] = {"YMIN": [], "YMAX": [], "YAVG": [], "SATMAX": []}
    for key, value in _STAT.findall(proc.stdout):
        sums[key].append(float(value))
    return {k: (sum(v) / len(v) if v else 0.0) for k, v in sums.items()}


def enhance_filter(stats: Dict[str, float]) -> tuple[str, List[str]]:
    """Filter chain and a human-readable list of what it changes. Empty chain = already fine.

    Each correction is judged by the extreme of the picture, never by its average: a presenter in white in front of a white
    wall has a high average brightness and a low average colour, and is still a well exposed, colourful picture (the scarf and
    the skin are as vivid as they should be). So the tonal range is stretched only as far as the darkest and brightest things
    really fall short of black and white, and colour is added only when nothing in the frame is colourful at all. Both are
    capped, because stretching the range also strengthens every colour by the same factor.
    """
    if not stats.get("YAVG"):
        return "", []
    notes: List[str] = []
    parts: List[str] = []
    low, high, avg, sat = stats["YMIN"], stats["YMAX"], stats["YAVG"], stats["SATMAX"]
    # Limited-range luma runs 16..235; six levels of slack on each side.
    black = min(MAX_STRETCH, max(0.0, (low - 16 - 6) / 219))
    white = max(1.0 - MAX_STRETCH, 1.0 - max(0.0, (235 - 6 - high) / 219))
    if black > 0.02 or white < 0.97:
        parts.append(f"colorlevels=rimin={black:.3f}:gimin={black:.3f}:bimin={black:.3f}:rimax={white:.3f}:gimax={white:.3f}:bimax={white:.3f}")
        notes.append("Stretched the tonal range a little (more contrast)")
    gamma = 1.0
    if avg < 80:
        gamma = min(1.5, 1 + (80 - avg) / 120)
        notes.append("Brightened a dark picture")
    elif avg > 170:
        gamma = max(0.8, 1 - (avg - 170) / 200)
        notes.append("Toned down an over-bright picture")
    saturation = 1.0
    if sat < COLOURLESS:
        saturation = min(MAX_COLOUR, 1 + (COLOURLESS - sat) / 120)
        notes.append("Added a little colour to a colourless picture")
    if abs(gamma - 1) > 0.03 or abs(saturation - 1) > 0.03:
        parts.append(f"eq=gamma={gamma:.3f}:saturation={saturation:.3f}")
    return ",".join(parts), notes


def enhance(src: Path, out: Path, cb: Progress) -> List[str]:
    info = probe_media(src)
    if cb:
        cb({"stage": "enhancing", "percent": 20.0})
    chain, notes = enhance_filter(measure(src, info["duration"]))
    if not chain:
        shutil.copyfile(src, out)
        return ["Already well exposed: nothing to correct"]
    _run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", chain, *_video_encoder_args("mp4", "high"),
          "-c:a", "copy", "-movflags", "+faststart", str(out)], "Correcting the picture")
    return notes


# ─────────────────────────────────────────────────────────────
# Recommendations
# ─────────────────────────────────────────────────────────────
def recommend(src: Path, brief: Optional[Dict[str, Any]] = None, analysis: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Which stages are worth running on this video, and why."""
    info = probe_media(src)
    out: List[Dict[str, Any]] = []
    issues = {i for f in (brief or {}).get("frames", []) for i in f.get("issues", [])}
    if info["height"] and min(info["width"], info["height"]) < 720:
        out.append({"op": "upscale", "why": f"The picture is small ({info['width']}x{info['height']}); AI upscaling adds real detail."})
    if "shaky" in issues:
        out.append({"op": "stabilize", "why": "The vision model saw shaky footage."})
    if info["fps"] < 29 and (analysis or {}).get("pace_score", 0) > 50:
        out.append({"op": "interpolate", "why": "Fast action at a low frame rate looks choppy; interpolation smooths it."})
    stats = measure(src, info["duration"], 6)
    _, notes = enhance_filter(stats)
    if notes or {"dark", "overexposed"} & issues:
        out.append({"op": "enhance", "why": "; ".join(notes) or "The picture looks too dark or too bright."})
    return out


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────
def run(src: Path, out_dir: Path, ops: Dict[str, Any], cb: Progress = None) -> Dict[str, Any]:
    """Run the requested stages in order; returns `{path, name, steps}`."""
    chosen = [k for k in ("stabilize", "upscale", "interpolate", "enhance") if ops.get(k)]
    if not chosen:
        raise ImproveError("Choose at least one improvement")
    out_dir.mkdir(parents=True, exist_ok=True)
    start = float(ops.get("start") or 0.0)
    length = max(0.0, float(ops.get("length") or 0.0))
    steps: List[Dict[str, Any]] = []
    current = src
    tmp_files: List[Path] = []
    try:
        if start > 0 or length > 0:
            # Cut the requested range once, so every stage below sees the same clip.
            trimmed = out_dir / f".{src.stem}_trim.mp4"
            tmp_files.append(trimmed)
            cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}"] + (["-t", f"{length:.3f}"] if length else [])
            _run(cmd + ["-i", str(src), *_video_encoder_args("mp4", "high"), "-c:a", "aac", "-b:a", "192k", str(trimmed)], "Cutting the range")
            current = trimmed
        for idx, op in enumerate(chosen):
            last = idx == len(chosen) - 1
            target = out_dir / f"{src.stem}_improved.mp4" if last else out_dir / f".{src.stem}_stage{idx}.mp4"
            if not last:
                tmp_files.append(target)
            lo, span = 100.0 * idx / len(chosen), 100.0 / len(chosen)

            def scaled(msg: Dict[str, Any], lo=lo, span=span) -> None:
                if cb:
                    cb({**msg, "percent": round(lo + span * float(msg.get("percent", 0)) / 100.0, 1)})

            opts = ops[op] if isinstance(ops[op], dict) else {}
            if op == "stabilize":
                stabilize(current, target, int(opts.get("smoothing", 15)), scaled)
                steps.append({"op": op})
            elif op == "upscale":
                steps.append({"op": op, **upscale(current, target, scale=int(opts.get("scale", 2)), model=str(opts.get("model", "fast")),
                                                  start=0.0, length=0.0, cb=scaled)})
            elif op == "interpolate":
                steps.append({"op": op, **interpolate(current, target, factor=int(opts.get("factor", 2)), mode=str(opts.get("mode", "smooth")),
                                                      start=0.0, length=0.0, cb=scaled)})
            else:
                steps.append({"op": op, "changes": enhance(current, target, scaled)})
            current = target
        return {"path": str(current), "name": current.name, "steps": steps}
    finally:
        for f in tmp_files:
            if f != current:
                f.unlink(missing_ok=True)
