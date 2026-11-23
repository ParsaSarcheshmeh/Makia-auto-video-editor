#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quality_detector.py — Comprehensive video and audio quality diagnostic engine.
Inspects container metadata, frame-level visual metrics (Laplacian sharpness,
temporal sensor noise, macroblocking artifacts, dynamic range/contrast, color vibrance),
and audio metrics (EBU R128 loudness, low-frequency rumble, vocal presence).
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import av
import numpy as np

from media_geometry import display_size


@dataclass
class VideoMetadata:
    width: int = 1920
    height: int = 1080
    aspect_ratio: str = "16:9"
    is_portrait: bool = False
    fps: float = 30.0
    duration: float = 0.0
    vcodec: str = ""
    acodec: str = ""
    pix_fmt: str = "yuv420p"
    bitrate_kbps: int = 0
    size_bytes: int = 0
    color_primaries: str = "bt709"
    color_transfer: str = "bt709"
    has_video: bool = False
    has_audio: bool = False
    audio_sample_rate: int = 44100
    audio_channels: int = 2
    audio_bitrate_kbps: int = 0


@dataclass
class VisualMetrics:
    sharpness_score: float = 50.0       # 0..100 (Laplacian variance)
    sharpness_raw: float = 100.0
    noise_score: float = 10.0           # 0..100 (temporal/spatial high-pass residual)
    noise_raw: float = 2.0
    blockiness_score: float = 0.0       # 0..100 (8x8 macroblocking discontinuity)
    contrast_score: float = 50.0        # 0..100 (luminance dynamic span p95 - p5)
    exposure_status: str = "balanced"   # "underexposed" | "balanced" | "overexposed"
    vibrance_score: float = 50.0        # 0..100 (UV plane standard deviation)
    banding_detected: bool = False
    letterbox_detected: bool = False
    crop_recommendation: Optional[str] = None
    metrics_available: bool = True   # False when no samples could be measured


@dataclass
class AudioMetrics:
    integrated_loudness_lufs: float = -24.0
    loudness_range_lu: float = 7.0
    true_peak_dbfs: float = -2.0
    low_rumble_ratio: float = 0.05       # ratio of <75Hz energy to total
    vocal_presence_score: float = 50.0   # 0..100 (2kHz-6kHz clarity)
    noise_floor_db: float = -60.0        # RMS of the quietest 15% of windows
    noise_score: float = 0.0             # 0..100, higher means more audible noise
    hiss_ratio: float = 0.0
    loudness_status: str = "quiet"       # "quiet" | "optimal" | "loud" | "clipping" | "unavailable" | "n/a"
    metrics_available: bool = True       # False when loudness was not actually measured


@dataclass
class QualityReport:
    file_path: str = ""
    metadata: VideoMetadata = field(default_factory=VideoMetadata)
    visual: VisualMetrics = field(default_factory=VisualMetrics)
    audio: AudioMetrics = field(default_factory=AudioMetrics)
    overall_quality_score: int = 70      # 0..100
    summary: str = ""
    recommendations: List[str] = field(default_factory=list)
    suggested_enhancements: Dict[str, Any] = field(default_factory=dict)
    suggested_compression: Dict[str, Any] = field(default_factory=dict)


def _validate_media_path(path: str | Path) -> Path:
    """Resolve the path and reject missing files, directories, FIFOs, and other non-regular files."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {p}")
    if not p.is_file():
        raise ValueError(f"Not a regular media file: {p}")
    return p


def _stderr_tail(text: Optional[str], limit: int = 200) -> str:
    """Short, single-line tail of a subprocess stderr for error messages."""
    tail = (text or "").strip().replace("\n", " ")
    return tail[-limit:] if tail else "unknown error"


def _parse_rate(value: Optional[str]) -> float:
    """Parse an ffprobe rational like "30000/1001" into a float; 0.0 when unparsable."""
    try:
        num, den = str(value).split("/")
        return float(num) / float(den) if float(den) else 0.0
    except Exception:
        return 0.0


def _duration_from_streams(streams: List[Dict[str, Any]]) -> float:
    """Best-effort duration from stream metadata when format.duration is absent."""
    best = 0.0
    for s in streams:
        d = 0.0
        try:
            if s.get("duration"):
                d = float(s["duration"])
            elif s.get("nb_frames") and _parse_rate(s.get("r_frame_rate")):
                d = float(s["nb_frames"]) / _parse_rate(s.get("r_frame_rate"))
            elif s.get("duration_ts") and s.get("time_base"):
                num, den = str(s["time_base"]).split("/")
                time_base = float(num) / float(den) if float(den) else 0.0
                d = float(s["duration_ts"]) * time_base
        except (TypeError, ValueError):
            d = 0.0
        if d > best:
            best = d
    return best


def _fallback_duration(path: Path) -> float:
    """Quick extra -show_streams probe used when the main probe exposes no duration."""
    cmd = ["ffprobe", "-v", "error", "-of", "json", "-show_streams", str(path)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
        data = json.loads(res.stdout or "{}")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return 0.0
    return _duration_from_streams(data.get("streams", []))


def probe_metadata(path: str | Path) -> VideoMetadata:
    """Extract container and stream metadata using ffprobe."""
    path = _validate_media_path(path)

    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path)
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"ffprobe timed out after 30s: {path.name}") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"ffprobe failed: {_stderr_tail(exc.stderr)}") from exc
    try:
        data = json.loads(res.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"ffprobe failed: unreadable probe output for {path.name}") from exc

    streams = data.get("streams", [])
    if not streams:
        raise ValueError(f"ffprobe failed: no media streams found in {path.name}")

    meta = VideoMetadata()
    meta.size_bytes = path.stat().st_size

    fmt = data.get("format", {})
    meta.duration = float(fmt.get("duration") or 0.0)
    if meta.duration <= 0:
        # Some MKV/TS/fMP4 containers expose no format.duration; derive it from stream data.
        meta.duration = _duration_from_streams(streams) or _fallback_duration(path)
    meta.bitrate_kbps = int(float(fmt.get("bit_rate") or 0) / 1000)

    for s in streams:
        ctype = s.get("codec_type")
        if ctype == "video" and not meta.vcodec:
            meta.has_video = True
            meta.width, meta.height = display_size(s)
            meta.width, meta.height = meta.width or 1920, meta.height or 1080
            meta.vcodec = s.get("codec_name") or ""
            meta.pix_fmt = s.get("pix_fmt") or "yuv420p"
            meta.color_primaries = s.get("color_primaries") or "bt709"
            meta.color_transfer = s.get("color_transfer") or "bt709"

            # framerate
            r_fps = s.get("r_frame_rate") or s.get("avg_frame_rate") or "30/1"
            try:
                num, den = r_fps.split("/")
                meta.fps = float(num) / float(den) if float(den) else 30.0
            except Exception:
                meta.fps = 30.0

            # portrait vs landscape
            meta.is_portrait = meta.height > meta.width
            if meta.is_portrait:
                meta.aspect_ratio = "9:16" if abs(meta.height / meta.width - 16 / 9) < 0.1 else f"{meta.width}:{meta.height}"
            else:
                meta.aspect_ratio = "16:9" if abs(meta.width / meta.height - 16 / 9) < 0.1 else f"{meta.width}:{meta.height}"

        elif ctype == "audio" and not meta.acodec:
            meta.has_audio = True
            meta.acodec = s.get("codec_name") or ""
            meta.audio_sample_rate = int(s.get("sample_rate") or 44100)
            meta.audio_channels = int(s.get("channels") or 2)
            ab = s.get("bit_rate")
            if ab:
                meta.audio_bitrate_kbps = int(float(ab) / 1000)

    return meta


def analyze_frames(path: str | Path, sample_count: int = 16) -> VisualMetrics:
    """Sample keyframes using PyAV to compute sharpness, noise, blockiness, contrast, vibrance."""
    path = _validate_media_path(path)
    try:
        container = av.open(str(path))
    except (av.error.FFmpegError, OSError) as exc:
        raise ValueError(f"Cannot open media file: {path.name}: {exc}") from exc
    vstream = next((s for s in container.streams if s.type == "video"), None)
    if not vstream:
        container.close()
        metrics = VisualMetrics()
        metrics.metrics_available = False
        return metrics

    # Multi-threaded decode: the seeks below each decode a frame, and letting
    # the codec use all cores cuts frame-sampling wall-time on HD/4K clips with
    # no effect on the pixels we measure.
    try:
        vstream.thread_type = "AUTO"
    except Exception:
        pass

    duration = float(vstream.duration * vstream.time_base) if vstream.duration else 10.0
    if duration <= 0:
        duration = 10.0

    # Determine seek timestamps evenly across duration (skip first and last 5%)
    step = (duration * 0.90) / max(sample_count, 1)
    timestamps = [duration * 0.05 + i * step for i in range(sample_count)]

    sharpness_list: List[float] = []
    contrast_list: List[float] = []
    p50_list: List[float] = []
    vibrance_list: List[float] = []
    blockiness_list: List[float] = []
    diffs_list: List[float] = []
    samples_ok = 0

    prev_gray: Optional[np.ndarray] = None

    for ts in timestamps:
        try:
            container.seek(int(ts / vstream.time_base), any_frame=False, stream=vstream)
            for frame in container.decode(vstream):
                # Convert to numpy array YUV/RGB
                img = frame.to_ndarray(format="yuv420p")
                h, w = frame.height, frame.width

                # Y channel
                y = img[:h, :w].astype(np.float32)

                # U and V channels
                u = img[h : h + h // 4, : w // 2].astype(np.float32)
                v = img[h + h // 4 :, : w // 2].astype(np.float32)

                # 1. Laplacian Sharpness
                # Quick 2D Laplacian discrete kernel [[0,1,0],[1,-4,1],[0,1,0]]
                lap = y[1:-1, 2:] + y[1:-1, :-2] + y[2:, 1:-1] + y[:-2, 1:-1] - 4.0 * y[1:-1, 1:-1]
                lap_var = float(np.var(lap))
                sharpness_list.append(lap_var)

                # 2. Contrast & Exposure
                p5, p50, p95 = np.percentile(y, [5, 50, 95])
                contrast_list.append(float(p95 - p5))
                p50_list.append(float(p50))

                # 3. Vibrance
                u_std = float(np.std(u))
                v_std = float(np.std(v))
                vibrance_list.append(u_std + v_std)

                # 4. Blockiness (difference at 8x8 boundaries vs intra-block)
                if h >= 64 and w >= 64:
                    # Column pairs across a block edge (8k+7 | 8k+8) against pairs inside a block (8k+3 | 8k+4).
                    # Later starts give fewer columns (one fewer when the width is a multiple of 8), so only the
                    # first `n` of each are paired; unequal shapes would fail the whole sample.
                    cols = y[:, 8:-8]
                    n = cols[:, 8::8].shape[1]
                    b_diff = np.abs(cols[:, 7::8][:, :n] - cols[:, 8::8])
                    i_diff = np.abs(cols[:, 3::8][:, :n] - cols[:, 4::8][:, :n])
                    mean_b = float(np.mean(b_diff))
                    mean_i = float(np.mean(i_diff)) + 1e-4
                    ratio = mean_b / mean_i
                    blockiness_list.append(ratio)

                # 5. Temporal noise estimation
                if prev_gray is not None and prev_gray.shape == y.shape:
                    diff = np.abs(y - prev_gray)
                    # Filter out big motion (>30 intensity jump), examine low-amplitude noise
                    subtle = diff[(diff > 0.5) & (diff < 20.0)]
                    if len(subtle) > 500:
                        diffs_list.append(float(np.mean(subtle)))

                prev_gray = y
                samples_ok += 1  # frame fully processed
                break  # process one frame per seek
        except Exception:
            continue

    container.close()

    metrics = VisualMetrics()
    metrics.metrics_available = samples_ok > 0

    # Calculate Sharpness Score (0..100)
    avg_sharp = float(np.mean(sharpness_list)) if sharpness_list else 100.0
    metrics.sharpness_raw = round(avg_sharp, 2)
    # Log scale mapping: 50 -> 40 score, 150 -> 70 score, 400 -> 95 score
    sharp_norm = min(100.0, max(0.0, (math.log10(max(avg_sharp, 1.0)) - 1.0) / 2.0 * 100.0))
    metrics.sharpness_score = round(sharp_norm, 1)

    # Calculate Contrast Score (0..100)
    avg_contrast = float(np.mean(contrast_list)) if contrast_list else 120.0
    metrics.contrast_score = round(min(100.0, max(0.0, (avg_contrast / 200.0) * 100.0)), 1)

    # Exposure status
    avg_p50 = float(np.mean(p50_list)) if p50_list else 128.0
    if avg_p50 < 80.0:
        metrics.exposure_status = "underexposed"
    elif avg_p50 > 175.0:
        metrics.exposure_status = "overexposed"
    else:
        metrics.exposure_status = "balanced"

    # Vibrance Score (0..100)
    avg_vib = float(np.mean(vibrance_list)) if vibrance_list else 35.0
    metrics.vibrance_score = round(min(100.0, max(0.0, (avg_vib / 50.0) * 100.0)), 1)

    # Noise score
    avg_noise = float(np.mean(diffs_list)) if diffs_list else 2.5
    metrics.noise_raw = round(avg_noise, 2)
    # 1.5 is very clean, 5.0 is noisy
    metrics.noise_score = round(min(100.0, max(0.0, (avg_noise / 6.0) * 100.0)), 1)

    # Blockiness score
    avg_block = float(np.mean(blockiness_list)) if blockiness_list else 1.0
    if avg_block > 1.12:
        metrics.blockiness_score = round(min(100.0, (avg_block - 1.0) * 400.0), 1)
    else:
        metrics.blockiness_score = 0.0

    return metrics


def analyze_audio_ebur128(path: str | Path) -> AudioMetrics:
    """Measure integrated loudness from the ebur128 summary, not the running meter.

    The filter prints a target of -23 LUFS on every frame and a summary afterwards.
    Reading the first "Integrated loudness" line reports that target, so every file
    used to look like -24 LUFS. Only the indented summary values are real.
    """
    path = _validate_media_path(path)
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", str(path),
        "-vn", "-sn", "-dn",
        "-filter:a", "ebur128=peak=true",
        "-f", "null", "-"
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"ffmpeg ebur128 analysis timed out after 900s: {path.name}") from exc
    out = proc.stderr or ""

    metrics = AudioMetrics()
    summary = out.split("Summary:", 1)[-1] if "Summary:" in out else ""
    integrated = re.search(r"^\s+I:\s+(-?[\d.]+)\s+LUFS", summary, re.M)
    loudness_range = re.search(r"^\s+LRA:\s+(-?[\d.]+)\s+LU\b", summary, re.M)
    true_peak = re.search(r"^\s+Peak:\s+(-?[\d.]+)\s+dBFS", summary, re.M)

    if proc.returncode != 0 or not integrated:
        # Measurement failed: report "unmeasured" instead of fabricating -24 LUFS / "quiet".
        metrics.metrics_available = False
        metrics.loudness_status = "unavailable"
        return metrics

    metrics.integrated_loudness_lufs = round(float(integrated.group(1)), 1)
    if loudness_range:
        metrics.loudness_range_lu = round(float(loudness_range.group(1)), 1)
    if true_peak:
        metrics.true_peak_dbfs = round(float(true_peak.group(1)), 1)

    # Status determination
    if metrics.true_peak_dbfs > -0.1:
        metrics.loudness_status = "clipping"
    elif metrics.integrated_loudness_lufs < -20.0:
        metrics.loudness_status = "quiet"
    elif metrics.integrated_loudness_lufs > -11.0:
        metrics.loudness_status = "loud"
    else:
        metrics.loudness_status = "optimal"

    return metrics


def analyze_audio_noise(path: str | Path) -> Optional[Dict[str, float]]:
    """Extract a short WAV and measure hiss, rumble, and the quiet-window noise floor.

    Returns None when the probe could not be measured, so callers do not present
    fabricated defaults as measurements.
    """
    from audio_restorer import measure_noise_profile

    path = _validate_media_path(path)
    cache_dir = Path(__file__).resolve().parent.parent / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    wav_path = cache_dir / f"{path.stem}_noise_probe_{uuid4().hex}.wav"
    cmd = [
        "ffmpeg", "-y", "-hide_banner",
        "-ss", "0.4", "-t", "18",
        "-i", str(path),
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    try:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"Audio noise probe timed out after 300s: {path.name}") from exc
        if proc.returncode != 0 or not wav_path.exists():
            return None
        try:
            return measure_noise_profile(wav_path)
        except Exception:
            return None
    finally:
        wav_path.unlink(missing_ok=True)


class VideoQualityDetector:
    """Main diagnostic class coordinating metadata, visual metrics, audio analysis, and AI suggestions."""

    def __init__(self, video_path: str | Path):
        self.video_path = Path(video_path).resolve()

    def analyze(self) -> QualityReport:
        meta = probe_metadata(self.video_path)

        # Visual sampling (PyAV) and the two audio passes (ffmpeg) are fully
        # independent and mostly release the GIL, so run them concurrently
        # instead of serially — this is the analysis that fires on every load.
        from concurrent.futures import ThreadPoolExecutor

        visual = VisualMetrics()
        audio = AudioMetrics()
        noise: Optional[Dict[str, float]] = None

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_visual = pool.submit(analyze_frames, self.video_path)
            f_audio = pool.submit(analyze_audio_ebur128, self.video_path) if meta.has_audio else None
            f_noise = pool.submit(analyze_audio_noise, self.video_path) if meta.has_audio else None
            try:
                visual = f_visual.result()
            except Exception:
                visual = VisualMetrics()
                visual.metrics_available = False
            if f_audio is not None:
                try:
                    audio = f_audio.result()
                except Exception:
                    audio = AudioMetrics()
            if f_noise is not None:
                try:
                    noise = f_noise.result()
                except Exception:
                    noise = None

        if meta.has_audio and noise:
            audio.noise_floor_db = float(noise.get("noise_floor_db", -60.0))
            audio.noise_score = float(noise.get("noise_score", 0.0))
            audio.hiss_ratio = float(noise.get("hiss_ratio", 0.0))
            audio.low_rumble_ratio = float(noise.get("rumble_ratio", audio.low_rumble_ratio))

        recs: List[str] = []
        enhancements: Dict[str, Any] = {}
        compression: Dict[str, Any] = {}

        # 1. Resolution & Upscale Check
        target_w, target_h = (1080, 1920) if meta.is_portrait else (1920, 1080)
        needs_upscale = meta.width < target_w or meta.height < target_h
        if needs_upscale:
            recs.append(f"Resolution is {meta.width}x{meta.height}. Recommend high-fidelity Lanczos upscaling to {target_w}x{target_h}.")
            enhancements["upscale"] = {
                "enabled": True,
                "target_width": target_w,
                "target_height": target_h,
                "filter": "lanczos",
                "dither": "error_diffusion"
            }

        # 2. Sharpness & Detail
        if visual.sharpness_score < 60.0:
            cas_strength = 0.42 if visual.sharpness_score < 40.0 else 0.32
            recs.append(f"Video appears slightly soft (Sharpness Score: {visual.sharpness_score}/100). Recommend AMD Contrast Adaptive Sharpening (CAS {cas_strength}).")
            enhancements["sharpen"] = {
                "enabled": True,
                "type": "cas",
                "strength": cas_strength
            }
        else:
            enhancements["sharpen"] = {"enabled": False, "type": "cas", "strength": 0.15}

        # 3. Noise / Grain
        if visual.noise_score > 35.0 or visual.noise_raw > 3.0:
            recs.append(f"Detected camera/sensor noise (Noise Score: {visual.noise_score}/100). Recommend dual temporal/spatial denoising.")
            enhancements["denoise"] = {
                "enabled": True,
                "temporal": 0.08,
                "spatial": 2.0
            }
        else:
            enhancements["denoise"] = {"enabled": False, "temporal": 0.04, "spatial": 1.0}

        # 4. Macroblocking / Deblocking
        if visual.blockiness_score > 20.0:
            recs.append("Compression macroblocking detected. Recommend deblocking filter.")
            enhancements["deblock"] = {"enabled": True, "filter": "weak", "block": 4}
        else:
            enhancements["deblock"] = {"enabled": False}

        # 5. Contrast & Vibrance Color Grading
        contrast_boost = 1.0
        saturation_boost = 1.0
        brightness_adjust = 0.0

        if visual.contrast_score < 60.0:
            contrast_boost = 1.06
            recs.append("Contrast is slightly flat. Recommend adaptive curve enhancement.")

        if visual.vibrance_score < 60.0:
            saturation_boost = 1.08
            recs.append("Color saturation is subdued. Recommend vibrance enhancement.")

        if visual.exposure_status == "underexposed":
            brightness_adjust = 0.02
            recs.append("Footage is underexposed in shadow regions.")
        elif visual.exposure_status == "overexposed":
            brightness_adjust = -0.02
            recs.append("Highlights appear washed out.")

        enhancements["color_grade"] = {
            "enabled": (contrast_boost != 1.0 or saturation_boost != 1.0 or brightness_adjust != 0.0),
            "contrast": contrast_boost,
            "saturation": saturation_boost,
            "brightness": brightness_adjust,
            "deband": True
        }

        # 6. Audio restoration: noise removal, presence, and loudness
        if meta.has_audio:
            from audio_restorer import suggest_audio_enhancement

            audio_cfg = suggest_audio_enhancement(
                {
                    "noise_score": audio.noise_score,
                    "noise_floor_db": audio.noise_floor_db,
                    "rumble_ratio": audio.low_rumble_ratio,
                    "hiss_ratio": audio.hiss_ratio,
                },
                audio.loudness_status,
                audio.integrated_loudness_lufs,
            )
            enhancements["audio"] = audio_cfg
            if audio_cfg.get("denoise"):
                engine_name = "RNNoise AI" if audio_cfg.get("denoise_engine") == "ai" else "FFT"
                recs.append(
                    f"Audio noise floor is {audio.noise_floor_db} dB (score {audio.noise_score}/100). "
                    f"Recommend {engine_name} noise removal plus vocal restoration."
                )
            if audio_cfg.get("loudnorm"):
                recs.append(
                    f"Audio loudness is {audio.integrated_loudness_lufs} LUFS ({audio.loudness_status}). "
                    "Recommend standardizing to -14 LUFS."
                )

        # 7. Compression Recommendations
        # Estimate bloat: if bitrate is > 20 Mbps on 1080p, it can be shrunk 65% with NVENC HEVC / AV1
        is_bloated = meta.bitrate_kbps > 15000
        recs.append(f"Source bitrate is {meta.bitrate_kbps} kbps ({meta.size_bytes / (1024*1024):.1f} MB). High efficiency compression can save ~60% size while preserving full visual quality.")
        # Codec families: the compressor uses the graphics card's encoder for them when it works and the processor's otherwise (hwenc.py).
        compression = {
            "recommended_codec": "h264",
            "recommended_cq": 21,
            "estimated_saving_pct": 60 if is_bloated else 35,
            "preset": "p6",
            "target_options": [
                {"label": "Universal Compatible (H.264)", "codec": "h264", "cq": 20, "desc": "Plays on every device and inside this app"},
                {"label": "Smart Lossless (CQ 21)", "codec": "h264", "cq": 21, "desc": "Visually indistinguishable, much smaller"},
                {"label": "Discord / Email (< 25 MB)", "codec": "h264", "target_mb": 24, "desc": "Strict budget under 25MB"},
                {"label": "AV1 Ultra Efficiency", "codec": "av1", "cq": 23, "desc": "Next-gen AV1, maximum compression"},
                {"label": "HEVC Smallest (may not preview)", "codec": "hevc", "cq": 21, "desc": "Smallest files — HEVC often cannot play in the browser"},
            ]
        }

        # Overall Score calculation
        score = 80
        if needs_upscale:
            score -= 10
        if visual.sharpness_score < 50:
            score -= 8
        if visual.noise_score > 40:
            score -= 8
        if visual.contrast_score < 50:
            score -= 6
        if meta.has_audio:
            if audio.loudness_status in ("quiet", "clipping"):
                score -= 5
            if audio.noise_score > 45:
                score -= 8
        score = max(20, min(98, score))

        summary = (
            f"{meta.width}x{meta.height} {meta.aspect_ratio} ({'Portrait' if meta.is_portrait else 'Landscape'}) video, "
            f"{meta.fps:.1f} fps, {meta.duration:.1f}s. "
            f"Quality Score: {score}/100. "
            f"{len(recs)} enhancement opportunities identified."
        )

        return QualityReport(
            file_path=str(self.video_path),
            metadata=meta,
            visual=visual,
            audio=audio,
            overall_quality_score=score,
            summary=summary,
            recommendations=recs,
            suggested_enhancements=enhancements,
            suggested_compression=compression
        )


def analyze_video(path: str | Path) -> dict:
    """Convenience helper returning dict suitable for JSON API responses."""
    detector = VideoQualityDetector(path)
    report = detector.analyze()
    return asdict(report)


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else ""
    if target and Path(target).exists():
        print(f"Testing quality detector on {target}...")
        res = analyze_video(target)
        print(json.dumps(res, indent=2))
    else:
        print("Usage: python3 backend/quality_detector.py <video file>")
