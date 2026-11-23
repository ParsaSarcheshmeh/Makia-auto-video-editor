"""Only the presenter's voice: other people talking, music and room noise are taken out of a recording.

    report = voice_focus.focus(Path("audio_leveled.wav"), Path("focused.wav"))

A noise remover (DeepFilterNet, auto/audio_clean.py) keeps everything that sounds like speech, so a second person talking
in the room comes through untouched (measured: 1.5 dB quieter). This step removes them. Three small models, all on the
processor, none of them generative, so no word is ever invented:

1. **Separation.** MossFormer2 (Alibaba ClearerVoice, 16 kHz, 91 MB) splits a few seconds of sound into two streams. It
   was trained to pull two talkers apart, and what is neither (music, hiss) mostly lands in the stream of the weaker one.
   The recording is cut into windows of `WINDOW` seconds that overlap by `OVERLAP`; each window is separated on its own.
2. **Whose stream is it?** The model does not know which stream is the presenter, and the order changes from window to
   window. A voiceprint model (NVIDIA TitaNet-small, 40 MB; of five tried it told one presenter from four other
   Persian speakers most clearly) turns each stream into a vector; the stream closer to the
   presenter's voiceprint is theirs. The presenter's voiceprint is the saved one when the user has taught the studio
   their voice (`enroll`), else it is found in the recording itself: the voice in the louder stream of most windows,
   refined a few times (the person holding the phone is the loudest voice in their own video). A window where neither
   stream sounds like the presenter is one where they are silent: nothing is kept from it.
3. **Carving it out of the full-quality sound.** The separated stream is 16 kHz and would sound dull. Instead it is used
   as a guide: for every 10 ms and every frequency, how much of the sound is the presenter's (`mask`). That share is
   applied to the original 48 kHz sound. Above 8 kHz, where the guide cannot see, each moment uses the share it found
   between 3 and 8 kHz. What is left is the presenter's own recording with the rest turned down, not a re-synthesis.

Measured on a lesson mixed with four other Persian speakers, music and hiss (the numbers are in the README): the other
voices drop by more than 20 dB in the presenter's pauses and the transcript of the result is as accurate as the
transcript of the clean voice.

Separation is the slow part (about 1.5 s of work per second of sound on the processor), so by default only the windows in
which the speaker model (manual/speakers.py) hears somebody other than the main speaker are separated; the rest is the
presenter alone and is passed through for the noise remover. `thorough=True` separates everything, which also takes out
music under the voice.

What it cannot do: two voices are the model's limit, so three people talking at once are not fully separated; and a
voice that sounds very like the presenter's (a close relative of the same sex) can be mistaken for them.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "ai" / "voice"
SEPARATOR = MODELS / "mossformer2-ss-16k.int8.onnx"
VOICEPRINT = MODELS / "nemo_en_titanet_small.onnx"
PRINT_FILE = ROOT / "memory" / "voiceprint.json"

RATE = 16000                # what both models hear
FULL = 48000                # what is written
WINDOW = 4.0                # seconds separated at once (the length the separator's export was checked at)
OVERLAP = 0.5               # seconds two windows share; they are cross-faded there
MIN_VOICE = 0.6             # seconds of sound a stream needs before its voiceprint means anything
SAME = 0.4                  # cosine similarity above which a stream is the presenter (her own streams measured 0.8, four other people at most 0.19)
FLOOR_DB = -36.0            # how far the rest is turned down: lower sounds gated, higher lets voices through
THREADS = 12

Progress = Optional[Callable[[float, str], None]]

_sessions: Dict[str, Any] = {}
_lock = threading.Lock()


def available() -> bool:
    """Both models are on disk and their runtimes can be imported."""
    import importlib.util

    return SEPARATOR.is_file() and VOICEPRINT.is_file() and all(importlib.util.find_spec(m) for m in ("onnxruntime", "sherpa_onnx"))


def _separator() -> Any:
    with _lock:
        if "sep" not in _sessions:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = THREADS
            _sessions["sep"] = ort.InferenceSession(str(SEPARATOR), opts, providers=["CPUExecutionProvider"])
        return _sessions["sep"]


def _printer() -> Any:
    with _lock:
        if "print" not in _sessions:
            import sherpa_onnx

            _sessions["print"] = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(VOICEPRINT), num_threads=4))
        return _sessions["print"]


def release() -> None:
    """Drop the loaded models (about 400 MB of ordinary memory)."""
    with _lock:
        _sessions.clear()


def _decode(path: Path, rate: int) -> np.ndarray:
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"], capture_output=True, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError("could not read the sound: " + proc.stderr.decode("utf-8", "replace")[-200:])
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def voiceprint(audio: np.ndarray) -> Optional[np.ndarray]:
    """A unit vector that describes the voice in 16 kHz `audio`, or None when there is too little sound to tell."""
    loud = np.abs(audio) > 0.01 * (np.abs(audio).max() + 1e-9)
    if loud.sum() < MIN_VOICE * RATE:
        return None
    ex = _printer()
    stream = ex.create_stream()
    stream.accept_waveform(RATE, audio.astype(np.float32))
    stream.input_finished()
    if not ex.is_ready(stream):
        return None
    v = np.asarray(ex.compute(stream), dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else None


def separate(piece: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The two streams MossFormer2 hears in a piece of 16 kHz sound, each as long as the piece and at the piece's own level.

    The model's output level is arbitrary (about five times the input), so the two streams are scaled, by least squares,
    to the gains with which they add up to the piece again.
    """
    n = len(piece)
    x = piece if n >= RATE else np.concatenate([piece, np.zeros(RATE - n, dtype=np.float32)])      # under a second the model has nothing to work with
    with _lock:
        sess = _sessions.get("sep")
    sess = sess or _separator()
    a, b = [np.asarray(y[0], dtype=np.float32) for y in sess.run(None, {"inputs": x[None, :].astype(np.float32)})]
    fit = lambda y: np.concatenate([y, np.zeros(max(0, n - len(y)), dtype=np.float32)])[:n]
    a, b = fit(a), fit(b)
    gains, *_ = np.linalg.lstsq(np.stack([a, b], axis=1), piece, rcond=None)
    return a * abs(float(gains[0])), b * abs(float(gains[1]))


def windows(total: int) -> List[Tuple[int, int]]:
    """Sample ranges of WINDOW seconds, each starting OVERLAP before the last one ended, that cover `total` samples."""
    size, step = int(WINDOW * RATE), int((WINDOW - OVERLAP) * RATE)
    out, a = [], 0
    while a < total:
        b = min(total, a + size)
        if total - b < RATE:            # do not leave a last window shorter than a second
            b = total
        out.append((a, b))
        if b == total:
            break
        a += step
    return out


def find_presenter(prints: List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]], energy: List[Tuple[float, float]],
                   known: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """The presenter's voiceprint: `known` when the user taught it, else the voice of the louder stream in most windows.

    Starts from the energy-weighted mean of every window's louder stream, then three times keeps only the streams that
    sound like that mean and averages again, so a window where somebody else was the louder one stops pulling it away.
    """
    if known is not None:
        return known
    firsts = [(p[0] if e[0] >= e[1] else p[1], max(e)) for p, e in zip(prints, energy)]
    firsts = [(v, w) for v, w in firsts if v is not None]
    if not firsts:
        return None
    ref = sum(v * w for v, w in firsts)
    ref = ref / (np.linalg.norm(ref) + 1e-9)
    every = [(v, e[k]) for p, e in zip(prints, energy) for k, v in enumerate(p) if v is not None]
    for _ in range(3):
        close = [(v, w) for v, w in every if float(np.dot(v, ref)) >= SAME]
        if not close:
            break
        ref = sum(v * w for v, w in close)
        ref = ref / (np.linalg.norm(ref) + 1e-9)
    return ref


def _stft(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    win = np.hanning(size + 1)[:-1].astype(np.float32)
    pad = np.concatenate([np.zeros(size - hop, dtype=np.float32), x, np.zeros(size, dtype=np.float32)])
    count = 1 + (len(pad) - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(count)[:, None]
    return np.fft.rfft(pad[idx] * win, axis=1)


def _istft(spec: np.ndarray, size: int, hop: int, length: int) -> np.ndarray:
    win = np.hanning(size + 1)[:-1].astype(np.float32)
    frames = np.fft.irfft(spec, n=size, axis=1).astype(np.float32) * win
    out = np.zeros(hop * (len(frames) - 1) + size, dtype=np.float32)
    norm = np.zeros_like(out)
    for k, frame in enumerate(frames):
        out[k * hop: k * hop + size] += frame
        norm[k * hop: k * hop + size] += win * win
    out = out / np.maximum(norm, 1e-6)
    return out[size - hop: size - hop + length]


def mask(target: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """For every 10 ms and every 25 Hz up to 8 kHz: the share of the sound that is the presenter's (0 to 1).

    `target` and `rest` are the presenter's stream and everything else, both 16 kHz. The share is a Wiener ratio of their
    energies, smoothed over three frames so single bins do not flicker.
    """
    t = np.abs(_stft(target, 640, 160)) ** 2
    r = np.abs(_stft(rest, 640, 160)) ** 2
    m = t / (t + r + 1e-10)
    m[1:-1] = (m[:-2] + m[1:-1] + m[2:]) / 3
    return m.astype(np.float32)


def carve(full: np.ndarray, low_mask: np.ndarray, floor_db: float = FLOOR_DB) -> np.ndarray:
    """Apply a 0-8 kHz mask to 48 kHz sound. Above 8 kHz every frame uses the share it has between 3 and 8 kHz."""
    spec = _stft(full, 1920, 480)                       # 40 ms windows, 10 ms steps, 25 Hz bins: the same grid as the mask
    frames = min(len(spec), len(low_mask))
    spec, low = spec[:frames], low_mask[:frames]
    gain = np.ones((frames, spec.shape[1]), dtype=np.float32)
    gain[:, :321] = low[:, :321]
    weight = np.abs(spec[:, 120:321]) ** 2 + 1e-12      # 3-8 kHz, weighted by how much sound is there
    gain[:, 321:] = ((low[:, 120:321] * weight).sum(axis=1) / weight.sum(axis=1))[:, None]
    floor = 10 ** (floor_db / 20)
    gain = floor + (1 - floor) * gain
    return _istft(spec * gain, 1920, 480, len(full))


def load_print() -> Optional[np.ndarray]:
    """The voiceprint the user saved with `enroll`, or None."""
    try:
        data = json.loads(PRINT_FILE.read_text(encoding="utf-8"))
        v = np.asarray(data["vector"], dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-9) if v.size else None
    except (OSError, ValueError, KeyError):
        return None


def enroll(media: Path, start: float = 0.0, end: Optional[float] = None) -> Dict[str, Any]:
    """Remember the voice heard in `media` between `start` and `end` as "my voice" for every later recording.

    The stretch should hold the user alone, for ten seconds or more. Raises ValueError when it is too short or too quiet.
    """
    audio = _decode(media, RATE)
    audio = audio[int(start * RATE): int(end * RATE) if end else None]
    if len(audio) < 3 * RATE:
        raise ValueError("Pick at least three seconds where only you are talking (ten is better).")
    v = voiceprint(audio)
    if v is None:
        raise ValueError("That stretch is too quiet to learn a voice from.")
    PRINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    PRINT_FILE.write_text(json.dumps({"vector": [round(float(x), 6) for x in v], "seconds": round(len(audio) / RATE, 1), "saved": int(time.time()), "source": Path(media).name}), encoding="utf-8")
    return {"seconds": round(len(audio) / RATE, 1), "source": Path(media).name}


def forget() -> None:
    PRINT_FILE.unlink(missing_ok=True)


def status() -> Dict[str, Any]:
    out: Dict[str, Any] = {"available": available(), "enrolled": False}
    try:
        data = json.loads(PRINT_FILE.read_text(encoding="utf-8"))
        out.update({"enrolled": True, "seconds": data.get("seconds"), "source": data.get("source"), "saved": data.get("saved")})
    except (OSError, ValueError):
        pass
    return out


def crowded(src: Path, total: int) -> Optional[List[bool]]:
    """For every window: does the speaker model hear anybody besides the main speaker in it? None when it cannot say."""
    try:
        from manual import speakers

        if not speakers.available():
            return None
        found = speakers.diarize(src, src.parent)
    except Exception:
        return None
    if not found.get("speakers"):
        return None
    main = max(found["speakers"], key=lambda s: s["seconds"])["id"]
    others = [(t["start"] - 0.5, t["end"] + 0.5) for t in found["turns"] if t["speaker"] != main]
    return [any(a / RATE < hi and b / RATE > lo for lo, hi in others) for a, b in windows(total)]


def focus(src: Path, dst: Path, *, progress: Progress = None, floor_db: float = FLOOR_DB, thorough: bool = False) -> Dict[str, Any]:
    """Write `dst` (48 kHz mono) with only the presenter's voice from `src`. Returns what was found.

    `{"ok", "seconds", "windows", "separated", "kept", "silenced", "others_db", "enrolled", "note"}`: `kept` windows held the presenter,
    `silenced` ones did not, `others_db` is how much quieter the result is than the source over the silenced windows.
    When no presenter can be found (`ok` False) nothing is written and the caller keeps the source.
    """
    started = time.time()
    say = lambda f, m: progress and progress(f, m)
    full = _decode(src, FULL)
    low = _decode(src, RATE)
    spans = windows(len(low))
    busy = None if thorough else crowded(src, len(low))
    if busy is not None and not any(busy):
        return {"ok": False, "note": "nobody else is heard talking in this recording", "seconds": round(time.time() - started, 1), "windows": len(spans), "separated": 0}
    streams: List[Tuple[np.ndarray, np.ndarray]] = []
    prints: List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = []
    energy: List[Tuple[float, float]] = []
    for n, (a, b) in enumerate(spans):
        say(0.85 * n / len(spans), "separating the voices")
        if busy is not None and not busy[n]:
            streams.append((low[a:b].copy(), np.zeros(b - a, dtype=np.float32)))        # the main speaker alone: nothing to pull apart
            prints.append((None, None))
            energy.append((0.0, 0.0))
            continue
        s0, s1 = separate(low[a:b])
        streams.append((s0, s1))
        prints.append((voiceprint(s0), voiceprint(s1)))
        energy.append((float(np.dot(s0, s0)), float(np.dot(s1, s1))))
    known = load_print()
    ref = find_presenter(prints, energy, known)
    if ref is None:
        return {"ok": False, "note": "no voice was found in this recording", "seconds": round(time.time() - started, 1)}

    say(0.88, "keeping the presenter's voice")
    target = np.zeros(len(low), dtype=np.float32)
    fade = int(OVERLAP * RATE)
    kept, silenced = 0, []
    for n, ((a, b), (s0, s1), (p0, p1)) in enumerate(zip(spans, streams, prints)):
        c0 = float(np.dot(p0, ref)) if p0 is not None else -1.0
        c1 = float(np.dot(p1, ref)) if p1 is not None else -1.0
        if busy is not None and not busy[n]:
            piece = s0
            kept += 1
        elif max(c0, c1) >= SAME:
            piece = s0 if c0 >= c1 else s1
            kept += 1
        else:
            piece = np.zeros(b - a, dtype=np.float32)       # the presenter is not talking here
            silenced.append((a, b))
        ramp = np.ones(b - a, dtype=np.float32)
        if a > 0:
            k = min(fade, b - a)
            ramp[:k] = np.linspace(0, 1, k, dtype=np.float32)
            target[a: a + k] *= np.linspace(1, 0, k, dtype=np.float32)
        target[a:b] += piece * ramp
    result = carve(full, mask(target, low - target), floor_db)

    others_db = 0.0
    if silenced:
        before = np.concatenate([low[a:b] for a, b in silenced])
        after_low = np.concatenate([result[a * 3: b * 3] for a, b in silenced])
        others_db = round(10 * float(np.log10((np.mean(after_low ** 2) + 1e-12) / (np.mean(before ** 2) + 1e-12))), 1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), result, FULL, subtype="FLOAT")
    say(1.0, "only the presenter is left")
    return {"ok": True, "seconds": round(time.time() - started, 1), "windows": len(spans), "separated": sum(busy) if busy is not None else len(spans), "kept": kept, "silenced": len(silenced),
            "others_db": others_db, "enrolled": known is not None, "note": ""}
