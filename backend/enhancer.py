#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
enhancer.py — Intelligent FFmpeg enhancement pipeline.
Builds adaptive filter graphs for deblocking, denoising, Lanczos upscaling,
AMD CAS sharpening, debanding, contrast/saturation curve, and audio vocal mastering.
Also provides instant A/B comparison frame/clip extraction for the WebUI.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import hwenc

PROGRESS_RE = re.compile(
    r"time=-?(?P<time>\d+:\d+:\d+(?:\.\d+)?).*?speed=\s*(?P<speed>[\d\.]+|N/A)x?"
)
FRAME_RE = re.compile(r"frame=\s*(\d+)\s+fps=\s*([\d\.]+)")


def _time_to_seconds(t_str: str) -> float:
    try:
        parts = t_str.strip().split(":")
        if len(parts) == 3:
            h, m, s = parts
            return float(h) * 3600 + float(m) * 60 + float(s)
        elif len(parts) == 2:
            m, s = parts
            return float(m) * 60 + float(s)
        return float(parts[0])
    except Exception:
        return 0.0


# Allowed tokens for every free-form config string that reaches a filtergraph.
# Values are whitelisted against the legal ffmpeg option values (verified with
# `ffmpeg -h filter=zscale`, `ffmpeg -h filter=deblock`) and must consist only
# of [A-Za-z0-9_.-] characters — anything else falls back to the default.
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_DEBLOCK_FILTERS = ("weak", "strong")
_SHARPEN_TYPES = ("cas", "unsharp")
_ZSCALE_FILTERS = (
    "point", "bilinear", "bicubic", "spline16", "spline36", "spline64", "lanczos",
)
_ZSCALE_DITHERS = ("none", "ordered", "random", "error_diffusion")
_SWSCALE_FLAGS = {
    "point": "neighbor", "bilinear": "bilinear", "bicubic": "bicubic",
    "spline16": "spline", "spline36": "spline", "spline64": "spline",
    "lanczos": "lanczos",
}


def _safe_token(value: Any, allowed: Tuple[str, ...], default: str) -> str:
    """Whitelist a free-form config string before it can reach a filtergraph."""
    if not isinstance(value, str):
        return default
    token = value.strip()
    if not _SAFE_TOKEN_RE.match(token) or token not in allowed:
        return default
    return token


def _safe_int(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        iv = int(float(value))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, iv))


def _safe_float(value: Any, default: float, lo: float, hi: float) -> float:
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return default
    if fv != fv:  # NaN
        return default
    return max(lo, min(hi, fv))


def _probe_video_size(path: str | Path) -> Optional[Tuple[int, int]]:
    """Return (width, height) of the first video stream, or None when unknown."""
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=s=x:p=0", str(path),
            ],
            capture_output=True, text=True, timeout=15, check=False,
        )
        w_str, _, h_str = (res.stdout or "").strip().partition("x")
        w, h = int(w_str), int(h_str)
        return (w, h) if w > 0 and h > 0 else None
    except Exception:
        return None


def _fit_within(src_w: int, src_h: int, tgt_w: int, tgt_h: int) -> Tuple[int, int]:
    """Largest even WxH that fits inside tgt_w x tgt_h keeping the source aspect."""
    k = min(tgt_w / src_w, tgt_h / src_h)
    out_w = max(2, int(src_w * k) // 2 * 2)
    out_h = max(2, int(src_h * k) // 2 * 2)
    return out_w, out_h


def build_enhancement_filters(
    cfg: Dict[str, Any],
    channels: int = 2,
    input_path: Optional[str | Path] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Build video and audio filtergraph strings from config dictionary."""
    v_filters = []
    a_filters = []

    # 1. Deblock
    deblock_cfg = cfg.get("deblock", {})
    if deblock_cfg.get("enabled"):
        filt = _safe_token(deblock_cfg.get("filter"), _DEBLOCK_FILTERS, "weak")
        blk = _safe_int(deblock_cfg.get("block"), 4, 2, 64)
        v_filters.append(f"deblock=filter={filt}:block={blk}")

    # 2. Denoise (atadenoise temporal + hqdn3d spatial)
    denoise_cfg = cfg.get("denoise", {})
    if denoise_cfg.get("enabled"):
        temp = _safe_float(denoise_cfg.get("temporal"), 0.08, 0.001, 1.0)
        spat = _safe_float(denoise_cfg.get("spatial"), 2.0, 0.0, 30.0)
        v_filters.append(f"atadenoise=0a={temp:.4f}:0b={temp:.4f}")
        v_filters.append(f"hqdn3d={spat:.2f}:{spat:.2f}:{spat*1.5:.2f}:{spat*1.5:.2f}")

    # 3. Upscale (zscale Lanczos with error diffusion dither)
    upscale_cfg = cfg.get("upscale", {})
    if upscale_cfg.get("enabled"):
        tw = _safe_int(upscale_cfg.get("target_width"), 1080, 16, 7680)
        th = _safe_int(upscale_cfg.get("target_height"), 1920, 16, 7680)
        filt = _safe_token(upscale_cfg.get("filter"), _ZSCALE_FILTERS, "lanczos")
        dither = _safe_token(upscale_cfg.get("dither"), _ZSCALE_DITHERS, "error_diffusion")
        if input_path:
            src_dims = _probe_video_size(input_path)
            if src_dims:
                tw, th = _fit_within(src_dims[0], src_dims[1], tw, th)
        tw = max(2, tw // 2 * 2)
        th = max(2, th // 2 * 2)
        v_filters.append(f"zscale=w={tw}:h={th}:filter={filt}:dither={dither}")

    # 4. Sharpen (AMD CAS or unsharp)
    sharpen_cfg = cfg.get("sharpen", {})
    if sharpen_cfg.get("enabled"):
        st = _safe_float(sharpen_cfg.get("strength"), 0.40, 0.0, 1.0)
        sh_type = _safe_token(sharpen_cfg.get("type"), _SHARPEN_TYPES, "cas")
        if sh_type == "cas":
            v_filters.append(f"cas=strength={st:.2f}")
        else:
            v_filters.append(f"unsharp=5:5:{st*2.0:.2f}:5:5:0.0")

    # 5. Deband only when a color grade is requested. Defaulting this on
    # made audio-only enhancement re-encode a debanded picture.
    cg_cfg = cfg.get("color_grade", {})
    if cg_cfg.get("enabled") and cg_cfg.get("deband", True):
        v_filters.append("deband=range=16:blur=false:direction=6.28")

    # 6. Color Grade (Contrast, Saturation, Brightness)
    if cg_cfg.get("enabled"):
        c = _safe_float(cg_cfg.get("contrast"), 1.05, 0.1, 3.0)
        s = _safe_float(cg_cfg.get("saturation"), 1.08, 0.0, 3.0)
        b = _safe_float(cg_cfg.get("brightness"), 0.0, -1.0, 1.0)
        v_filters.append(f"eq=contrast={c:.4f}:saturation={s:.4f}:brightness={b:.4f}")

    from audio_restorer import build_audio_filters

    vf_str = ",".join(v_filters) if v_filters else None
    af_str = build_audio_filters(cfg, channels=channels)
    return vf_str, af_str


def generate_ab_comparison_frame(
    video_path: str | Path,
    output_image_path: str | Path,
    cfg: Dict[str, Any],
    timestamp_sec: float = 3.0
) -> Path:
    """
    Generate a side-by-side (Split Screen: Left = Original, Right = Enhanced)
    comparison JPG image at a specific timestamp.
    """
    video_path = Path(video_path).resolve()
    out_path = Path(output_image_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vf_str, _ = build_enhancement_filters(cfg, input_path=video_path)
    enh_chain = vf_str if vf_str else "null"
    # Ensure both sides scale to identical height and even width for hstack
    fc = (
        f"[0:v]split=2[orig][to_enh];"
        f"[to_enh]{enh_chain}[enh];"
        f"[orig]scale=-2:720,setsar=1,drawtext=text='ORIGINAL':fontcolor=white:fontsize=28:box=1:boxcolor=black@0.6:boxborderw=6:x=20:y=20[left];"
        f"[enh]scale=-2:720,setsar=1,drawtext=text='ENHANCED':fontcolor=yellow:fontsize=28:box=1:boxcolor=black@0.6:boxborderw=6:x=20:y=20[right];"
        f"[left][right]hstack=inputs=2[outv]"
    )

    cmd = [
        "ffmpeg", "-y", "-ss", str(timestamp_sec),
        "-i", str(video_path),
        "-filter_complex", fc,
        "-map", "[outv]",
        "-vframes", "1",
        "-q:v", "2",
        str(out_path)
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return out_path


def _available_encoders() -> frozenset[str]:
    """The video encoders that really work on this machine (hwenc.py: a listed NVENC encoder without an NVIDIA card is left out)."""
    return frozenset(name for name in ("hevc_nvenc", "h264_nvenc", "av1_nvenc", "libx264") if hwenc.has(name))


def enhance_video(
    input_path: str | Path,
    output_path: str | Path,
    cfg: Dict[str, Any],
    total_duration: float = 0.0,
    audio_channels: int = 2,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None
) -> Path:
    """Enhance video with the configured filtergraph and a hardware encoder when present."""
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vf_str, af_str = build_enhancement_filters(cfg, channels=audio_channels, input_path=input_path)

    cmd = ["ffmpeg", "-y", "-i", str(input_path)]

    if vf_str:
        cmd.extend(["-vf", vf_str])
    if af_str:
        cmd.extend(["-af", af_str])
    # A run that touches only the sound (or only the picture) copies the other stream untouched: faster, and no quality lost.
    copy_video = not vf_str
    copy_audio = not af_str

    encoders = _available_encoders()
    requested = str(cfg.get("video_codec") or "")
    if requested not in encoders:
        # H.264 first: HEVC/AV1 outputs often cannot play back in the browser.
        if "h264_nvenc" in encoders:
            requested = "h264_nvenc"
        elif "libx264" in encoders:
            requested = "libx264"
        else:
            requested = next(iter(encoders)) if encoders else "libx264"

    if copy_video:
        cmd.extend(["-c:v", "copy"])
    elif requested.endswith("_nvenc"):
        cmd.extend([
            "-c:v", requested,
            "-preset", "p6",
            "-rc", "vbr",
            "-cq", "18",
            "-b:v", "0",
            "-spatial-aq", "1",
            "-temporal-aq", "1",
            "-pix_fmt", "yuv420p",
        ])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"])

    if copy_audio:
        cmd.extend(["-c:a", "copy"])
    else:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ac", str(max(1, audio_channels))])
    cmd.extend(["-movflags", "+faststart", str(output_path)])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        bufsize=1
    )

    # Monitor progress from stderr
    stderr_buf = []
    try:
        while True:
            line = proc.stderr.readline() if proc.stderr else ""
            if not line:
                if proc.poll() is not None:
                    break
                continue
            stderr_buf.append(line)
            m = PROGRESS_RE.search(line)
            if m and progress_callback and total_duration > 0:
                cur_sec = _time_to_seconds(m.group("time"))
                pct = min(99.9, round((cur_sec / total_duration) * 100.0, 1))
                frame_match = FRAME_RE.search(line)
                progress_callback({
                    "stage": "enhancing",
                    "percent": pct,
                    "fps": float(frame_match.group(2)) if frame_match else 0.0,
                    "speed": m.group("speed"),
                    "time_sec": cur_sec,
                    "total_sec": total_duration
                })

        rc = proc.wait()
        if rc != 0:
            err_msg = "".join(stderr_buf[-20:])
            raise RuntimeError(f"FFmpeg enhancement failed (code {rc}):\n{err_msg}")
    finally:
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()

    if progress_callback:
        progress_callback({"stage": "enhancing", "percent": 100.0})

    return output_path
