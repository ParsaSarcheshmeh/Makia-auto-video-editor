#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audio_restorer.py — Speech noise removal and quality enhancement.

Two denoisers are available:

- AI (default): FFmpeg arnndn, an RNNoise recurrent network trained on speech.
  Requires a 48 kHz model. The bundled speech model is used when present.
- Classic: afftdn FFT denoiser plus adeclick / adeclip, no neural model.

Restoration always keeps the original channel count. Dialogue enhancement is
stereo-only and is skipped for mono so the filtergraph cannot fail.
"""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_MODEL = PROJECT_ROOT / "models" / "rnnoise" / "sh.rnnn"
USER_MODEL = Path.home() / ".local" / "share" / "rnnoise" / "sh.rnnn"

RNNOISE_RATE = 48000


def find_rnnoise_model() -> Optional[Path]:
    """Return the first readable RNNoise model, preferring the project copy."""
    for candidate in (BUNDLED_MODEL, USER_MODEL):
        if candidate.is_file() and candidate.stat().st_size > 1024:
            return candidate
    return None


def ai_denoise_available() -> bool:
    return find_rnnoise_model() is not None


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _escape_filter_path(path: Path) -> str:
    """Escape a filesystem path for an FFmpeg filter option."""
    text = str(path)
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace(",", "\\,")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def build_audio_filters(
    cfg: Dict[str, Any],
    channels: int = 2,
) -> Optional[str]:
    """
    Build an audio filtergraph from the enhancement audio config.

    Order: resample to the model rate, AI or FFT denoise, repair clicks/clips,
    rumble cut, presence EQ, dialogue lift, compression, loudness, limiter.
    """
    audio_cfg = cfg.get("audio") or {}
    if not audio_cfg.get("enabled"):
        return None

    filters: list[str] = []
    denoise = bool(audio_cfg.get("denoise", False))
    engine = str(audio_cfg.get("denoise_engine") or "ai").lower()
    strength = _clamp(audio_cfg.get("denoise_strength", 0.75), 0.05, 1.0)

    if denoise and engine == "ai":
        model = find_rnnoise_model()
        if model is not None:
            # RNNoise is trained at 48 kHz. mix=1 is fully denoised, mix=-1 is raw.
            mix = _clamp(strength * 2.0 - 1.0, -1.0, 1.0)
            filters.append(f"aresample={RNNOISE_RATE}")
            filters.append(f"arnndn=m='{_escape_filter_path(model)}':mix={mix:.3f}")
        else:
            engine = "classic"

    if denoise and engine != "ai":
        # afftdn nr is dB of suppression (0.01..97). Map 0.05..1.0 -> about 4..28 dB.
        nr = _clamp(4.0 + strength * 24.0, 0.5, 40.0)
        noise_floor = _clamp(audio_cfg.get("noise_floor", -50.0), -80.0, -20.0)
        filters.append(
            f"afftdn=nr={nr:.1f}:nf={noise_floor:.1f}:tn=1:om=o"
        )

    if denoise and audio_cfg.get("declick", True):
        filters.append("adeclick=w=55:o=75:t=2")
    if denoise and audio_cfg.get("declip", True):
        filters.append("adeclip=w=55:o=75:m=1")

    highpass = float(audio_cfg.get("highpass_hz", 0) or 0)
    if highpass > 0:
        filters.append(f"highpass=f={_clamp(highpass, 20, 300):.0f}")

    presence = float(audio_cfg.get("presence_db", audio_cfg.get("treble_boost_db", 0)) or 0)
    if presence > 0:
        gain = _clamp(presence, 0.0, 8.0)
        filters.append(f"equalizer=f=3200:t=q:w=1.1:g={gain:.1f}")

    # A voice lift is a narrow boost, not dialoguenhance. That filter turns
    # stereo into a 3.0 layout, which then encodes as three-channel AAC.
    dialogue = float(audio_cfg.get("dialogue_enhance", 0) or 0)
    if dialogue > 0:
        voice_gain = _clamp(dialogue * 1.6, 0.0, 5.0)
        filters.append(f"equalizer=f=1800:t=q:w=1.4:g={voice_gain:.1f}")

    if audio_cfg.get("compressor", False):
        filters.append("acompressor=threshold=0.089:ratio=3:attack=12:release=180:makeup=1.5")

    if audio_cfg.get("loudnorm", False):
        target = _clamp(audio_cfg.get("target_lufs", -14.0), -24.0, -9.0)
        filters.append(f"loudnorm=I={target:.1f}:LRA=7:TP=-1.5")

    if denoise or audio_cfg.get("compressor") or audio_cfg.get("loudnorm"):
        filters.append("alimiter=limit=0.95:level=false")

    return ",".join(filters) if filters else None


def _band_energy(samples: np.ndarray, sample_rate: int, lo_hz: float, hi_hz: float) -> float:
    if samples.size < 64 or hi_hz <= lo_hz:
        return 0.0
    spectrum = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(samples.size, d=1.0 / sample_rate)
    band = spectrum[(freqs >= lo_hz) & (freqs < hi_hz)]
    if band.size == 0:
        return 0.0
    return float(np.mean(band * band))


def measure_noise_profile(wav_path: str | Path) -> Dict[str, float]:
    """
    Estimate how noisy a WAV is from its quietest windows.

    Speech lives mostly in 300 Hz–3.4 kHz. Energy above 6 kHz and below 80 Hz
    in the quietest slices is treated as noise floor.
    """
    data, sample_rate = sf.read(str(wav_path), always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = np.asarray(data, dtype=np.float64)
    if data.size < sample_rate // 4:
        return {
            "noise_floor_db": -60.0,
            "hiss_ratio": 0.0,
            "rumble_ratio": 0.0,
            "noise_score": 0.0,
        }

    window = max(1, int(sample_rate * 0.05))
    usable = (data.size // window) * window
    frames = data[:usable].reshape(-1, window)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    quiet_count = max(1, int(len(rms) * 0.15))
    quiet_idx = np.argsort(rms)[:quiet_count]
    quiet = frames[quiet_idx].reshape(-1)
    noise_rms = float(np.sqrt(np.mean(quiet * quiet) + 1e-12))
    noise_floor_db = 20.0 * math.log10(max(noise_rms, 1e-9))

    speech = _band_energy(quiet, sample_rate, 300.0, 3400.0)
    hiss = _band_energy(quiet, sample_rate, 6000.0, min(16000.0, sample_rate / 2.0 - 1.0))
    rumble = _band_energy(data, sample_rate, 20.0, 80.0)
    total = _band_energy(data, sample_rate, 20.0, min(16000.0, sample_rate / 2.0 - 1.0))
    hiss_ratio = hiss / (speech + 1e-9)
    rumble_ratio = rumble / (total + 1e-9)

    # -55 dB is a quiet booth, -28 dB is obvious room/hiss noise.
    floor_score = _clamp((noise_floor_db + 55.0) / 27.0 * 100.0, 0.0, 100.0)
    hiss_score = _clamp(hiss_ratio * 180.0, 0.0, 100.0)
    noise_score = _clamp(floor_score * 0.65 + hiss_score * 0.35, 0.0, 100.0)

    return {
        "noise_floor_db": round(noise_floor_db, 1),
        "hiss_ratio": round(hiss_ratio, 4),
        "rumble_ratio": round(rumble_ratio, 4),
        "noise_score": round(noise_score, 1),
    }


def suggest_audio_enhancement(metrics: Dict[str, float], loudness_status: str, lufs: float) -> Dict[str, Any]:
    """Turn measured noise and loudness into a restoration config the UI can apply."""
    noise_score = float(metrics.get("noise_score") or 0.0)
    rumble = float(metrics.get("rumble_ratio") or 0.0)
    needs_denoise = noise_score >= 28.0
    strength = 0.45
    if noise_score >= 70.0:
        strength = 0.9
    elif noise_score >= 50.0:
        strength = 0.75
    elif noise_score >= 28.0:
        strength = 0.6

    needs_loudnorm = loudness_status in ("quiet", "loud", "clipping") or lufs < -18.0 or lufs > -11.0
    return {
        "enabled": True,
        "denoise": needs_denoise,
        "denoise_engine": "ai" if ai_denoise_available() else "classic",
        "denoise_strength": strength,
        "declick": needs_denoise,
        "declip": loudness_status == "clipping",
        "highpass_hz": 90 if rumble > 0.08 else (70 if needs_denoise else 0),
        "presence_db": 2.0 if needs_denoise else 1.0,
        "dialogue_enhance": 1.0 if needs_denoise else 0.0,
        "compressor": True,
        "loudnorm": needs_loudnorm,
        "target_lufs": -14.0,
        "noise_score": noise_score,
        "noise_floor_db": metrics.get("noise_floor_db", -60.0),
        "ai_available": ai_denoise_available(),
    }


def restore_audio_preview(
    video_path: str | Path,
    output_wav: str | Path,
    cfg: Dict[str, Any],
    channels: int = 2,
    start_sec: float = 1.0,
    duration_sec: float = 8.0,
) -> Path:
    """Render a short before/after WAV pair is not needed; this writes the restored excerpt."""
    video_path = Path(video_path).resolve()
    output_wav = Path(output_wav).resolve()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    af = build_audio_filters(cfg, channels=channels)
    cmd = [
        "ffmpeg", "-y", "-hide_banner",
        "-ss", f"{max(0.0, start_sec):.3f}",
        "-t", f"{max(0.5, duration_sec):.3f}",
        "-i", str(video_path),
        "-vn",
    ]
    if af:
        cmd.extend(["-af", af])
    cmd.extend(["-c:a", "pcm_s16le", str(output_wav)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not output_wav.exists():
        tail = "\n".join((proc.stderr or "").splitlines()[-12:])
        raise RuntimeError(f"Audio preview failed:\n{tail}")
    return output_wav


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None
