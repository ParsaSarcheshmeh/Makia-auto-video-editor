"""OmniVoice: natural speech for the companion bridge, made on this computer.

What it is
----------
OmniVoice (k2-fsa, 0.6B parameters, 600+ languages) through omnivoice.cpp's HTTP server (engines/omnivoice.cpp, a GGML
port). Its language model is quantized to NVFP4 (models/ai/speech/omnivoice/omnivoice-base-NVFP4.gguf, made from the
BF16 weights with the engine's own quantize tool), which on this card was the fastest build measured (about 0.8-0.9 s
for a Persian sentence, against 1.0-1.2 s for Q4_K_M, Q8_0 and BF16) and as clear as BF16 when its speech was
transcribed back.

Sharing the card
----------------
The card is small and the chat model comes first. So the server runs its language model on the GPU but its audio codec
on the processor (OV_CODEC_DEVICE=CPU, an option added to omnivoice.cpp): about 0.56 GB of video memory instead of
1.1 GB, which fits beside Gemma, for about 0.3 s more per sentence. It is a guest of the card (runtimes.card_guests):
whenever the studio starts a heavy engine (Gemma, the picture model, music) `free_gpu` sends it away first, and it starts
again by itself on the next sentence when there is room (`MIN_FREE_MB`). When there is no room, `speak` returns None and
the caller uses another voice.

Voices
------
Each voice is a short clip made once with OmniVoice's own voice design and a fixed seed (voices/<gender>-<fa|en>.wav and
its transcript), registered as a cloned voice when the server starts, so every sentence is the same person. The clips
are registered as pre-encoded codes (<name>.rvq, made once with `omnivoice-codec --device CPU -i <name>.wav`) when
present, which saves encoding them again on every start. Persian text is spoken from the Persian clip, everything else
from the English one. A cloned voice whose loudness the server was not told comes out 6-12 dB quiet, so every result
is brought to one level (`_finish`).

    wav = speak("سلام! چطوری؟", "omni-female", 1.0)   # bytes of a 24 kHz WAV, or None
"""
from __future__ import annotations

import atexit
import base64
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import httpx

from ai import catalog, runtimes

ENGINE = runtimes.ROOT / "engines" / "omnivoice.cpp" / "build" / "tts-server"
FOLDER = catalog.MODELS_DIR / "speech" / "omnivoice"
MODEL = FOLDER / "omnivoice-base-NVFP4.gguf"
CODEC = FOLDER / "omnivoice-tokenizer-Q8_0.gguf"
VOICES = {"omni-female": "female", "omni-male": "male"}
NAMES = {"omni-female": "Makia (woman)", "omni-male": "Makia (man)"}
MIN_FREE_MB = 760            # the server needs about 560 MB; the rest is room for the chat model's own growth
_PERSIAN = re.compile(r"[؀-ۿ]")

_lock = threading.Lock()
_proc: Optional[subprocess.Popen] = None
_port = 0
_failed_until = 0.0          # after a failed start, wait before trying again instead of retrying on every sentence


def ready() -> bool:
    """Engine built, model files and voice clips present."""
    return ENGINE.is_file() and MODEL.is_file() and CODEC.is_file() and all(
        (FOLDER / "voices" / f"{g}-{l}.wav").is_file() for g in VOICES.values() for l in ("fa", "en"))


def running() -> bool:
    return _proc is not None and _proc.poll() is None


def listing() -> List[Dict[str, str]]:
    return [{"id": vid, "name": NAMES[vid], "language": "fa+en"} for vid in VOICES] if ready() else []


def vram_mb() -> int:
    """Video memory the running server holds, in MiB (0 when it is not running or nvidia-smi cannot say)."""
    proc = _proc
    if proc is None or proc.poll() is not None:
        return 0
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            pid, mb = (part.strip() for part in line.split(","))
            if int(pid) == proc.pid:
                return int(mb)
    except Exception:  # noqa: BLE001 - no NVIDIA tools or an odd line: unknown
        pass
    return 0


def _free_vram_mb() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return int(out.split()[0])
    except Exception:  # noqa: BLE001 - no NVIDIA tools: treat as no room
        return 0


def leave() -> None:
    """Stop the server and give its video memory back (called by runtimes.free_gpu before a heavy engine starts)."""
    global _proc
    with _lock:
        proc, _proc = _proc, None
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


# The server runs in its own session (like the studio's other engines), so nothing stops it when this process ends: without
# this it would outlive the studio and keep its video memory. runtimes.stop_all does the same for llama, sd and ace.
atexit.register(leave)


def _start() -> Optional[str]:
    """The server's address, starting it when needed and possible. Caller holds _lock.

    It loads only while it holds the studio's engine swap lock (runtimes._swap_lock), taken without waiting: no engine
    can start while OmniVoice loads, and when one is starting right now this sentence uses another voice instead of
    loading next to it and running the card out of memory. Taking it without waiting also rules out a deadlock with
    free_gpu, which holds the swap lock and then calls `leave` (which takes _lock)."""
    if running():
        return f"http://127.0.0.1:{_port}"
    if not ready() or time.time() < _failed_until:
        return None
    if not runtimes._swap_lock.acquire(blocking=False):
        return None
    try:
        if _free_vram_mb() < MIN_FREE_MB:
            return None
        return _launch()
    finally:
        runtimes._swap_lock.release()


def _launch() -> Optional[str]:
    """Start the server and register the voices; None (and a minute's pause before trying again) when it fails."""
    global _proc, _port, _failed_until
    port = runtimes._free_port()
    env = runtimes._child_env()
    env["OV_CODEC_DEVICE"] = "CPU"
    log = open(runtimes.LOG_DIR / "omnivoice.log", "w")
    proc = subprocess.Popen([str(ENGINE), "--model", str(MODEL), "--codec", str(CODEC), "--device", "CUDA0",
                             "--host", "127.0.0.1", "--port", str(port)], stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 60
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        try:
            if httpx.get(base + "/health", timeout=1.0, trust_env=False).status_code == 200:
                break
        except Exception:  # noqa: BLE001 - still loading
            pass
        time.sleep(0.3)
    else:
        proc.kill()
    if proc.poll() is not None:
        _failed_until = time.time() + 60
        return None
    try:
        for gender in VOICES.values():
            for lang in ("fa", "en"):
                clip = FOLDER / "voices" / f"{gender}-{lang}"
                codes = clip.with_suffix(".rvq")
                payload = ({"rvq_b64": base64.b64encode(codes.read_bytes()).decode()} if codes.is_file() else
                           {"wav_b64": base64.b64encode(clip.with_suffix(".wav").read_bytes()).decode()})
                r = httpx.post(base + "/v1/audio/voices", timeout=60, trust_env=False, json={
                    "name": f"{gender}-{lang}", "ref_text": clip.with_suffix(".txt").read_text(encoding="utf-8").strip(),
                    **payload})
                r.raise_for_status()
    except Exception:  # noqa: BLE001 - a server without its voices is no use
        proc.kill()
        _failed_until = time.time() + 60
        return None
    _proc, _port = proc, port
    return base


def prepare() -> None:
    """Start the server in the background if it is not running, so the first sentence of the next answer does not wait
    for it (about 2 s). Called whenever the chat model is used: by the time its answer is written the voice is ready.
    Does nothing when it is running, starting, not installed, or there is no room."""
    if running() or not ready() or _lock.locked() or not runtimes.llama.alive():
        return                  # (with the chat model not loaded yet, its own start would send the voice away again)

    def go() -> None:
        with _lock:
            _start()

    threading.Thread(target=go, name="omnivoice-start", daemon=True).start()


def warm() -> None:
    """Like `prepare`, for a guest's chat model (MakiaChat's own LFM, which the studio does not run): that model has just
    loaded, so start the voice beside it now. Does nothing when it is running, starting, not installed, or there is no room."""
    if running() or not ready() or _lock.locked():
        return

    def go() -> None:
        with _lock:
            _start()

    threading.Thread(target=go, name="omnivoice-warm", daemon=True).start()


def speak(text: str, voice: str = "", speed: float = 1.0) -> Optional[bytes]:
    """A WAV of `text` in an OmniVoice voice, or None when OmniVoice cannot speak right now (no room on the card, not
    installed, or it failed); the caller then uses another voice."""
    gender = VOICES.get(voice, "female")
    persian = len(_PERSIAN.findall(text)) > len(text) * 0.2
    with _lock:
        base = _start()
    if not base:
        return None
    try:
        r = httpx.post(base + "/v1/audio/speech", timeout=120, trust_env=False, json={
            "input": text, "voice": f"{gender}-{'fa' if persian else 'en'}",
            "language": "Persian" if persian else ("English" if text.isascii() else ""), "response_format": "wav"})
        r.raise_for_status()
        wav = r.content
    except Exception:  # noqa: BLE001 - e.g. sent away mid-sentence by free_gpu
        return None
    return _finish(wav, max(0.5, min(2.0, speed)))


def _finish(wav: bytes, speed: float) -> bytes:
    """Every sentence at the same speaking level (peak at -1 dBFS, like the engine's own buffered output) and, when asked,
    faster or slower without a change of pitch (ffmpeg atempo). Returns the input unchanged if ffmpeg fails."""
    filters = ["dynaudnorm=f=150:g=15:p=0.89"]
    if abs(speed - 1.0) > 0.02:
        filters.append(f"atempo={speed:.2f}")
    with tempfile.TemporaryDirectory(prefix="omni_finish_") as tmp:
        src, out = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        src.write_bytes(wav)
        run = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-filter:a", ",".join(filters), str(out)],
                             capture_output=True, timeout=60)
        return out.read_bytes() if run.returncode == 0 and out.is_file() else wav


runtimes.card_guests.append(leave)
