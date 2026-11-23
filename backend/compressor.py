#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compressor.py — High-efficiency hardware-accelerated video compression engine.
Uses the NVIDIA card's encoders (NVENC AV1 / HEVC / H.264) when they work on this machine, and
the processor's (SVT-AV1 / x265 / x264) otherwise: see hwenc.py.
Modes: Smart Lossless CQ, Exact Target Size (MB), and Social Stream-ready.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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


def get_available_encoders() -> List[str]:
    """The video encoders that really work here, best first (hwenc.py tests the graphics card's ones by encoding)."""
    supported = ["av1_nvenc", "hevc_nvenc", "h264_nvenc", "libsvtav1", "libx265", "libx264"]
    return [enc for enc in supported if hwenc.has(enc)] or ["libx264"]


def compress_video(
    input_path: str | Path,
    output_path: str | Path,
    cfg: Dict[str, Any],
    duration_sec: float,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None
) -> Path:
    """
    Compress video according to configuration:
    - mode: "smart_cq" | "target_size" | "social"
    - codec: a family, "h264" | "hevc" | "av1" (the card's encoder when it works, else the processor's),
             or an encoder name such as "hevc_nvenc" / "libsvtav1" (falls back the same way, see hwenc.pick)
    - cq: 16..32
    - target_mb: float (if target_size)
    """
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # `codec` is a family ("h264", "hevc", "av1") or an encoder name; the graphics card's encoder is used when it works,
    # the processor's otherwise, and H.264 on the processor when neither of that family is there.
    codec = hwenc.pick(str(cfg.get("codec") or "h264"))

    mode = cfg.get("mode", "smart_cq")
    audio_bitrate_kbps = int(cfg.get("audio_bitrate_kbps", 160))

    bitrate_duration = duration_sec if duration_sec > 0 else 10.0
    v_kbps: Optional[int] = None
    if mode == "target_size":
        target_mb = float(cfg.get("target_mb", 24.0))
        total_kbps = (target_mb * 8192.0) / bitrate_duration
        v_kbps = max(250, int(total_kbps - audio_bitrate_kbps))

    cmd = ["ffmpeg", "-y", "-i", str(input_path), "-map", "0:v:0", "-map", "0:a?"]

    # Configure Video Encoder arguments
    if codec in ("hevc_nvenc", "av1_nvenc", "h264_nvenc"):
        cmd.extend(["-c:v", codec, "-preset", cfg.get("preset", "p6")])
        if v_kbps is not None:
            cmd.extend([
                "-b:v", f"{v_kbps}k",
                "-maxrate", f"{int(v_kbps * 1.35)}k",
                "-bufsize", f"{int(v_kbps * 2.0)}k",
                "-rc", "vbr"
            ])
        else:
            cq = int(cfg.get("cq", 21))
            cmd.extend([
                "-rc", "vbr",
                "-cq", str(cq),
                "-b:v", "0",
                "-spatial-aq", "1",
                "-temporal-aq", "1"
            ])
    elif codec == "libsvtav1":
        if v_kbps is not None:
            cmd.extend(["-c:v", "libsvtav1", "-b:v", f"{v_kbps}k", "-preset", "6"])
        else:
            crf = int(cfg.get("cq", cfg.get("crf", 26)))
            cmd.extend(["-c:v", "libsvtav1", "-crf", str(crf), "-preset", "6"])
    elif codec in ("libx265", "libx264"):
        if v_kbps is not None:
            cmd.extend([
                "-c:v", codec,
                "-b:v", f"{v_kbps}k",
                "-maxrate", f"{int(v_kbps * 1.35)}k",
                "-bufsize", f"{int(v_kbps * 2.0)}k",
                "-preset", "medium"
            ])
        else:
            crf = int(cfg.get("cq", cfg.get("crf", 22 if codec == "libx265" else 20)))
            cmd.extend(["-c:v", codec, "-crf", str(crf), "-preset", "medium"])

    # 8-bit 4:2:0 plays everywhere, and the NVIDIA encoders refuse 4:4:4 sources (screen recordings, some editors' exports).
    cmd.extend(["-pix_fmt", "yuv420p"])

    # Configure Audio
    cmd.extend([
        "-c:a", "aac",
        "-b:a", f"{audio_bitrate_kbps}k",
        "-movflags", "+faststart",
        str(output_path)
    ])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        bufsize=1
    )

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
            if m and progress_callback and duration_sec > 0:
                cur_sec = _time_to_seconds(m.group("time"))
                pct = min(99.9, round((cur_sec / duration_sec) * 100.0, 1))
                frame_match = FRAME_RE.search(line)
                progress_callback({
                    "stage": "compressing",
                    "percent": pct,
                    "fps": float(frame_match.group(2)) if frame_match else 0.0,
                    "speed": m.group("speed"),
                    "time_sec": cur_sec,
                    "total_sec": duration_sec
                })

        rc = proc.wait()
        if rc != 0:
            err_msg = "".join(stderr_buf[-20:])
            raise RuntimeError(f"FFmpeg compression failed (code {rc}):\n{err_msg}")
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
        progress_callback({"stage": "compressing", "percent": 100.0})

    return output_path
