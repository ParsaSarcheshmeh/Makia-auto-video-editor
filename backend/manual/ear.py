# -*- coding: utf-8 -*-
"""
ear.py — an AI model that listens for thinking sounds ("umm", "emm", "eee").

The model is classla/wav2vecbert2-filledPause (Apache-2.0): Meta's multilingual Wav2Vec2-BERT 2.0 speech encoder (trained on 4.5 M hours
of 143 languages, Persian included) with a small head that says, for every 20 ms of sound, "this is a filled pause" or "it is not".
It was fine-tuned on human-marked Slovenian speech and reaches F1 0.94 there, and holds up on Croatian, Serbian, Czech and Polish that it
never saw, because a filled pause sounds alike in every language: a held, voiced, vowel-like or nasal sound. It hears the sound itself,
so it does not matter whether Whisper wrote the word down.

How it is run here, without PyTorch: the network was exported once to ONNX (scripts/export_filled_pause.py), 8-bit, 0.6 GB, and runs on
onnxruntime. The input is what the network was trained on, 80 mel filter-bank values per 10 ms (Kaldi style), two steps stacked into 160
numbers per 20 ms, normalised over the piece. Pieces are at most 20 s (it was trained on at most 30 s) and cut at pauses, never in the
middle of a word, so the model always sees a whole sound.

`filled_pauses(audio)` returns [(start, end, confidence)] in seconds. Everything is numpy, so `features` can be checked on its own.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

RATE = 16000
FRAME = 0.02                       # seconds of sound per model output
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = PROJECT_ROOT / "models" / "ai" / "ears"
MODEL_FILE = MODEL_DIR / "filledpause-w2vbert-int8.onnx"
MAX_PIECE = 20.0                   # seconds of sound given to the model at once
THRESHOLD = 0.5

_session = None
_lock = threading.Lock()


# ───────────────────────── input features (Kaldi fbank, as Wav2Vec2-BERT expects) ─────────────────────────
def _kaldi_mel_filters(bins: int = 80, fft: int = 512, low: float = 20.0, high: float = 8000.0) -> np.ndarray:
    """Triangular filters laid out in the mel domain with Kaldi's mel scale (1127 ln(1 + f / 700)): shape (fft // 2 + 1, bins)."""
    def mel(f: np.ndarray) -> np.ndarray:
        return 1127.0 * np.log(1.0 + f / 700.0)

    edges = np.linspace(mel(np.array(low)), mel(np.array(high)), bins + 2)
    freqs = mel(np.linspace(0.0, RATE / 2, fft // 2 + 1))
    lo, mid, hi = edges[:-2], edges[1:-1], edges[2:]
    up = (freqs[:, None] - lo[None, :]) / (mid - lo)[None, :]
    down = (hi[None, :] - freqs[:, None]) / (hi - mid)[None, :]
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float64)


_FILTERS = _kaldi_mel_filters()
# The Povey window: a (non-periodic) Hann window to the power 0.85.
_WINDOW = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400) / 399)) ** 0.85


def features(audio: np.ndarray) -> np.ndarray:
    """(frames, 160) float32 for a mono 16 kHz recording: 80 log-mel values per 10 ms, two steps side by side, normalised to zero mean and
    unit variance over the piece. A step of 25 ms is looked at (400 samples, Povey window, pre-emphasis 0.97, DC offset removed)."""
    x = np.asarray(audio, dtype=np.float64) * 32768.0
    n = 1 + (len(x) - 400) // 160 if len(x) >= 400 else 0
    if n < 2:
        return np.zeros((0, 160), dtype=np.float32)
    idx = np.arange(n)[:, None] * 160 + np.arange(400)[None, :]
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1] * (1 - 0.97), frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1)
    frames = frames * _WINDOW
    power = np.abs(np.fft.rfft(frames, 512, axis=1)) ** 2
    mel = np.log(np.maximum(power @ _FILTERS, 1.192092955078125e-07))
    mel = (mel - mel.mean(axis=0)) / np.sqrt(mel.var(axis=0) + 1e-7)
    even = (len(mel) // 2) * 2
    return mel[:even].reshape(even // 2, 160).astype(np.float32)


# ───────────────────────── running the network ─────────────────────────
def available() -> bool:
    """Whether the model file is on this computer and onnxruntime can be imported."""
    if not MODEL_FILE.is_file():
        return False
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _load():
    """The onnxruntime session (made once), on the processor. The model's weights are 8-bit, which the graphics card's
    runtime has no kernels for, and it is run beside stages that fill the card (auto/pipeline.py), so it stays off it."""
    global _session
    with _lock:
        if _session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.log_severity_level = 3
            _session = ort.InferenceSession(str(MODEL_FILE), sess_options=options, providers=["CPUExecutionProvider"])
        return _session


def _pieces(audio: np.ndarray) -> List[Tuple[int, int]]:
    """Sample ranges of at most MAX_PIECE seconds, each cut at the quietest 20 ms found in the last 4 seconds it could have, so no cut
    falls inside a word or inside the sound being looked for."""
    size = int(MAX_PIECE * RATE)
    if len(audio) <= size:
        return [(0, len(audio))]
    hop = int(RATE * FRAME)
    out: List[Tuple[int, int]] = []
    start = 0
    while len(audio) - start > size:
        a, b = start + size - 4 * RATE, start + size
        seg = audio[a:b]
        n = len(seg) // hop
        level = (seg[: n * hop].reshape(n, hop) ** 2).mean(axis=1)
        cut = a + int(np.argmin(level)) * hop + hop // 2
        out.append((start, cut))
        start = cut
    out.append((start, len(audio)))
    return out


def probabilities(audio: np.ndarray) -> np.ndarray:
    """For every 20 ms of the recording, how sure the model is that it is a filled pause (0..1)."""
    audio = np.asarray(audio, dtype=np.float32)
    session = _load()
    name = session.get_inputs()[0].name
    out: List[np.ndarray] = []
    for a, b in _pieces(audio):
        feats = features(audio[a:b])
        want = max(0, (b - a) // int(RATE * FRAME))
        if len(feats) == 0:
            out.append(np.zeros(want, dtype=np.float32))
            continue
        logits = session.run(None, {name: feats[None]})[0][0]
        e = np.exp(logits - logits.max(axis=-1, keepdims=True))
        p = (e[:, 1] / e.sum(axis=-1)).astype(np.float32)
        out.append(np.pad(p, (0, max(0, want - len(p))))[:want] if want else p)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def events(p: np.ndarray, threshold: float = THRESHOLD, min_len: float = 0.1, bridge: float = 0.06) -> List[Tuple[float, float, float]]:
    """(start, end, confidence) of every run of frames at or above `threshold`: gaps shorter than `bridge` seconds are closed first, and
    runs shorter than `min_len` seconds are dropped. The confidence is the highest value in the run."""
    on = p >= threshold
    out: List[Tuple[float, float, float]] = []
    i, n = 0, len(on)
    while i < n:
        if not on[i]:
            i += 1
            continue
        j = i
        while True:
            k = j
            while k < n and on[k]:
                k += 1
            nxt = k
            while nxt < n and not on[nxt]:
                nxt += 1
            if nxt < n and (nxt - k) * FRAME <= bridge:
                j = nxt
                continue
            j = k
            break
        if (j - i) * FRAME >= min_len:
            out.append((round(i * FRAME, 3), round(j * FRAME, 3), round(float(p[i:j].max()), 3)))
        i = j
    return out


def filled_pauses_of_file(path: Path, audio: np.ndarray, cache_dir: Optional[Path] = None) -> Optional[List[Tuple[float, float, float]]]:
    """`filled_pauses` for a media file, kept in `cache/` under a name made from the file's path, size, modification time and the model
    file's size, so the same recording is listened to once (the model needs about 0.4 s per second of sound on the processor)."""
    import hashlib
    import json

    cache_dir = Path(cache_dir) if cache_dir else PROJECT_ROOT / "cache"
    try:
        st, ms = path.stat(), MODEL_FILE.stat()
        key = hashlib.sha1(f"{path}|{st.st_size}|{int(st.st_mtime)}|{ms.st_size}|v1".encode()).hexdigest()[:16]
    except OSError:
        return filled_pauses(audio)
    saved = cache_dir / f"ear_{key}.json"
    if saved.is_file():
        try:
            return [tuple(x) for x in json.loads(saved.read_text(encoding="utf-8"))]
        except (OSError, ValueError):
            pass
    found = filled_pauses(audio)
    if found is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = saved.with_suffix(".tmp")
        tmp.write_text(json.dumps(found), encoding="utf-8")
        tmp.replace(saved)
    return found


def filled_pauses(audio: np.ndarray, threshold: float = THRESHOLD) -> Optional[List[Tuple[float, float, float]]]:
    """Where the model hears a thinking sound: [(start, end, confidence)] in seconds, or None when the model is not installed or fails."""
    if not available():
        return None
    try:
        return events(probabilities(audio), threshold)
    except Exception:
        return None
