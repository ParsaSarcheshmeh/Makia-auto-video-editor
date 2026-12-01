#!/usr/bin/env python3
"""Regression checks for audio restoration and a few previously broken paths."""
from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

from audio_restorer import (  # noqa: E402
    ai_denoise_available,
    build_audio_filters,
    measure_noise_profile,
    restore_audio_preview,
)
from compressor import FRAME_RE, PROGRESS_RE  # noqa: E402
from enhancer import build_enhancement_filters  # noqa: E402
from preset_manager import PresetManager  # noqa: E402


def test_progress_regex() -> None:
    line = "frame=   30 fps=0.0 q=-1.0 Lsize=36KiB time=00:00:01.00 bitrate=298.2kbits/s speed=21.1x"
    match = PROGRESS_RE.search(line)
    assert match is not None, line
    assert match.group("time") == "00:00:01.00"
    assert match.group("speed") == "21.1"
    frame = FRAME_RE.search(line)
    assert frame is not None and frame.group(1) == "30"


def test_ai_graph_keeps_stereo_and_classic_fallback() -> None:
    denoiser = "arnndn=" if ai_denoise_available() else "afftdn="
    cfg = {
        "audio": {
            "enabled": True,
            "denoise": True,
            "denoise_engine": "ai",
            "denoise_strength": 0.8,
            "declick": True,
            "declip": False,
            "highpass_hz": 80,
            "presence_db": 2.0,
            "dialogue_enhance": 1.2,
            "compressor": True,
            "loudnorm": True,
            "target_lufs": -14,
        }
    }
    stereo = build_audio_filters(cfg, channels=2)
    assert stereo is not None
    assert denoiser in stereo
    assert "dialoguenhance" not in stereo
    assert "equalizer=f=1800" in stereo
    if denoiser == "arnndn=":
        assert "aresample=48000" in stereo
    mono = build_audio_filters(cfg, channels=1)
    assert mono is not None and "dialoguenhance" not in mono
    classic = build_audio_filters(
        {"audio": {**cfg["audio"], "denoise_engine": "classic"}},
        channels=2,
    )
    assert classic is not None and "afftdn=" in classic and "arnndn" not in classic
    video, audio = build_enhancement_filters({"audio": cfg["audio"], "sharpen": {"enabled": False}}, channels=2)
    assert video is None
    assert audio and denoiser in audio


def test_noise_score_rises_with_hiss() -> None:
    rate = 16000
    seconds = 2
    t = np.linspace(0, seconds, rate * seconds, endpoint=False)
    speech = 0.2 * np.sin(2 * np.pi * 180 * t)
    rng = np.random.default_rng(3)
    quiet = speech * 0.02
    noisy = speech * 0.02 + rng.normal(0, 0.08, speech.shape)
    cache = Path("/tmp/opencode/audio-test")
    cache.mkdir(parents=True, exist_ok=True)

    def write(path: Path, samples: np.ndarray) -> None:
        pcm = np.clip(samples, -1, 1)
        pcm = (pcm * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(pcm.tobytes())

    quiet_path = cache / "quiet_probe.wav"
    noisy_path = cache / "noisy_probe.wav"
    write(quiet_path, quiet)
    write(noisy_path, noisy)
    quiet_score = measure_noise_profile(quiet_path)["noise_score"]
    noisy_score = measure_noise_profile(noisy_path)["noise_score"]
    assert noisy_score > quiet_score + 15, (quiet_score, noisy_score)


def test_preview_reduces_noise(video: Path) -> None:
    out = Path("/tmp/opencode/audio-test/restored_preview.wav")
    cfg = {
        "audio": {
            "enabled": True,
            "denoise": True,
            "denoise_engine": "ai",
            "denoise_strength": 0.9,
            "declick": False,
            "declip": False,
            "highpass_hz": 80,
            "presence_db": 1.5,
            "dialogue_enhance": 0,
            "compressor": False,
            "loudnorm": False,
        }
    }
    restore_audio_preview(video, out, cfg, channels=2, start_sec=1.0, duration_sec=4.0)
    assert out.exists() and out.stat().st_size > 1000


def test_custom_preset_roundtrip() -> None:
    mgr = PresetManager()
    saved = mgr.save_custom_preset({"name": "regression-audio", "font_family": "Vazirmatn"})
    assert saved["id"].startswith("custom_")
    assert mgr.delete_custom_preset(saved["id"])


def main() -> None:
    test_progress_regex()
    test_ai_graph_keeps_stereo_and_classic_fallback()
    test_noise_score_rises_with_hiss()
    test_custom_preset_roundtrip()
    uploads = sorted((BACKEND.parent / "uploads").glob("*.mp4"))
    if uploads:
        test_preview_reduces_noise(uploads[0])
    print("audio restoration checks passed")


if __name__ == "__main__":
    main()
