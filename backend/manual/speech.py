# -*- coding: utf-8 -*-
"""
speech.py — text to speech for voice-overs.

Writing a line in the Studio and getting a spoken audio file back, which is then placed on the timeline like any recorded
sound. The voices are Piper voices (small neural voices that run on the processor, no graphics card needed), downloaded
once from the Piper voice collection on Hugging Face by the app's own downloader (`ai.download`), which only fetches
addresses listed here, so the browser cannot ask for any other file.

A voice is two files in `models/ai/speech/`: `<id>.onnx` (the model) and `<id>.onnx.json` (its settings and how it turns
letters into sounds). The Persian voices read Persian script directly.
"""
from __future__ import annotations

import threading
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai import download
from ai.catalog import MODELS_DIR

SPEECH_DIR = MODELS_DIR / "speech"
BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
MAX_CHARS = 4000

# id -> (name, language, folder in the collection, approximate size in MB)
VOICES: Dict[str, Tuple[str, str, str, int]] = {
    "fa_IR-amir-medium": ("Amir", "fa", "fa/fa_IR/amir/medium", 64),
    "fa_IR-ganji-medium": ("Ganji", "fa", "fa/fa_IR/ganji/medium", 64),
    "fa_IR-gyro-medium": ("Gyro", "fa", "fa/fa_IR/gyro/medium", 63),
    "fa_IR-reza_ibrahim-medium": ("Reza", "fa", "fa/fa_IR/reza_ibrahim/medium", 64),
    "en_US-lessac-medium": ("Lessac", "en", "en/en_US/lessac/medium", 64),
    "en_US-amy-medium": ("Amy", "en", "en/en_US/amy/medium", 64),
}

_loaded: Dict[str, Any] = {}
_lock = threading.Lock()


def engine_ready() -> bool:
    """Whether the Piper package can be imported."""
    try:
        import piper  # noqa: F401
        return True
    except ImportError:
        return False


def files_of(voice_id: str) -> Tuple[Path, Path]:
    return SPEECH_DIR / f"{voice_id}.onnx", SPEECH_DIR / f"{voice_id}.onnx.json"


def installed(voice_id: str) -> bool:
    model, config = files_of(voice_id)
    return model.is_file() and config.is_file() and model.stat().st_size > 1_000_000 and not model.with_name(model.name + ".part").exists()


def status() -> Dict[str, Any]:
    voices: List[Dict[str, Any]] = []
    for vid, (name, lang, _, mb) in VOICES.items():
        job = download.get(f"speech_{vid}")
        voices.append({"id": vid, "name": name, "language": lang, "size_mb": mb, "installed": installed(vid),
                       "download": download.public(job) if job and job["state"] in ("queued", "running", "installing", "error") else None})
    return {"engine": engine_ready(), "voices": voices, "max_chars": MAX_CHARS}


def install(voice_id: str) -> Dict[str, Any]:
    """Start downloading a voice (both files). Returns the download's state; poll `status()` for progress."""
    if voice_id not in VOICES:
        raise ValueError("That voice is not in the list")
    _, _, folder, _ = VOICES[voice_id]
    model, config = files_of(voice_id)
    files = [(f"{BASE}{folder}/{voice_id}.onnx", model), (f"{BASE}{folder}/{voice_id}.onnx.json", config)]
    return download.start(f"speech_{voice_id}", files)


def _voice(voice_id: str) -> Any:
    from piper import PiperVoice

    with _lock:
        if voice_id not in _loaded:
            model, config = files_of(voice_id)
            _loaded[voice_id] = PiperVoice.load(model, config)
        return _loaded[voice_id]


def say(text: str, voice_id: str, out_dir: Path, speed: float = 1.0, volume: float = 1.0, steady: bool = False) -> Dict[str, Any]:
    """Speak `text` with a voice and save it as a WAV file in `out_dir`. Returns the path and the length in seconds.

    `speed` 1.0 is the voice's natural pace (0.5 is twice as slow, 2.0 twice as fast); `volume` multiplies the loudness.
    The voice varies a little every time it speaks (how long each sound is held, how it is coloured), as a person does.
    `steady` switches that off: the same text then gives the very same sound, which is what a test that measures the sound needs.
    """
    from piper import SynthesisConfig

    clean = " ".join(str(text).split())
    if not clean:
        raise ValueError("Write what the voice should say")
    if len(clean) > MAX_CHARS:
        raise ValueError(f"That is too long for one go ({len(clean)} letters). Split it into parts of {MAX_CHARS} letters at most.")
    if voice_id not in VOICES:
        raise ValueError("That voice is not in the list")
    if not engine_ready():
        raise ValueError("The speech engine is not installed. Run: pip install piper-tts")
    if not installed(voice_id):
        raise ValueError("Download this voice first")
    pace = max(0.4, min(2.5, float(speed)))
    config = SynthesisConfig(length_scale=1.0 / pace, volume=max(0.1, min(3.0, float(volume))), **({"noise_scale": 0.0, "noise_w_scale": 0.0} if steady else {}))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"voice_{voice_id}_{uuid.uuid4().hex[:6]}.wav"
    voice = _voice(voice_id)
    with wave.open(str(out), "wb") as wav:
        voice.synthesize_wav(clean, wav, syn_config=config)
    with wave.open(str(out), "rb") as wav:
        seconds = wav.getnframes() / float(wav.getframerate() or 1)
    if seconds < 0.05:
        out.unlink(missing_ok=True)
        raise ValueError("The voice could not read that text")
    return {"path": str(out), "name": f"{VOICES[voice_id][0]}: {clean[:40]}", "duration": round(seconds, 3)}
